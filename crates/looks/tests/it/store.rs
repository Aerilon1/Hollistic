//! The user store's format, the built-in table builder, name rules and preset files.

use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_looks::*;
use effectcraft_time::Tick;
use serde_json::{Value, json};

const BLUR: &str = "ec.blur.gaussian";

fn user_look(id: &str, name: &str, effect: Option<&str>) -> Look {
    Look {
        id: id.into(),
        kind: LookKind::EffectLook,
        name: name.into(),
        tags: vec![],
        effect: effect.map(str::to_string),
        version: 1,
        payload: json!({"params": []}),
        source: Source::User,
    }
}

#[test]
fn looks_json_round_trip() {
    let mut key = Keyframe::new(Tick::from_seconds_f64(0.5), KV::Scalar(3.0));
    key.spatial_in = [1.0, 2.0, 0.0];
    let l = Look {
        id: "user/3".into(),
        kind: LookKind::EffectLook,
        name: "Soft".into(),
        tags: vec!["blur".into()],
        effect: Some(BLUR.into()),
        version: 1,
        payload: json!({"params": [LookParam { path: "blurriness".into(), value: KV::Scalar(4.0), keys: vec![key], expression: None, unit: None }], "keep": ["dimensions"]}),
        source: Source::User,
    };
    let store = UserStore {
        looks: vec![l],
        favourites: vec!["user/3".into(), "ec.audio.eq/bass-boost".into()],
        recent: vec!["user/3".into()],
        next: 4,
        ..Default::default()
    };
    let text = serde_json::to_string(&store.to_json()).unwrap();
    assert_eq!(UserStore::parse(&text), store);
    assert_eq!(UserStore::parse(&store.to_text().unwrap()), store, "the pretty text reads back too");
    // Entries that aren't user looks (no name, a built-in's id) are left out.
    let mixed = json!({"version": 1, "looks": [{"id": "user/1"}, {"id": "ec.audio.eq/x", "name": "X"}, {"id": "user/2", "name": "Ok"}]});
    let parsed = UserStore::parse(&mixed.to_string());
    assert_eq!(parsed.looks.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), ["user/2"]);
    let mut st = parsed;
    assert_eq!(st.new_id(), "user/1");
    assert_eq!(st.new_id(), "user/3", "a used number is skipped");
}

#[test]
fn only_text_that_is_not_json_blocks_editing() {
    assert_eq!(problem_in(""), None);
    assert_eq!(problem_in("  \n"), None);
    assert_eq!(problem_in("\u{feff}{\"looks\": []}"), None, "a byte-order mark is fine");
    let why = problem_in("{ \"looks\": [ cut short").unwrap();
    assert!(why.contains("not valid JSON") && why.contains(LOOKS_FILE), "{why}");
}

#[test]
fn a_duplicate_built_in_id_keeps_the_first_and_a_bad_entry_is_left_out() {
    let a = r#"{"looks": [{"id": "x/one", "name": "One", "effect": "x", "params": [{"path": "p", "value": {"Scalar": 1.0}}]}, {"name": "no id"}]}"#;
    let b = r#"{"looks": [{"id": "x/one", "name": "Again", "effect": "x"}, {"id": "x/two", "name": "Two", "effect": "x"}]}"#;
    let all = builtin_looks_from(&[("a.json", a), ("b.json", b), ("broken.json", "{ nope")]);
    let ids: Vec<(&str, &str)> = all.iter().filter(|l| l.id.starts_with("x/")).map(|l| (l.id.as_str(), l.name.as_str())).collect();
    assert_eq!(ids, [("x/one", "One"), ("x/two", "Two")]);
    assert!(all.iter().any(|l| l.effect.as_deref() == Some(effectcraft_effects::audio_eq::ID)), "the EQ presets follow the files");
    assert_eq!(builtin_looks_from(&[]).len(), effectcraft_effects::audio_eq::PRESETS.len());
}

#[test]
fn unique_name_avoids_user_looks_and_the_effects_built_ins() {
    let builtins = builtin_looks_from(&[("a.json", r#"{"looks": [{"id": "x/soft", "name": "Soft", "effect": "x"}]}"#)]);
    let mut store = UserStore::default();
    assert_eq!(unique_name("Mine", Some("x"), &builtins, &store, None), "Mine");
    assert_eq!(unique_name("soft", Some("x"), &builtins, &store, None), "soft 2", "a built-in of the same effect, case-insensitive");
    assert_eq!(unique_name("Soft", Some("y"), &builtins, &store, None), "Soft", "another effect's built-in doesn't count");
    store.looks.push(user_look("user/1", "Mine", Some("x")));
    store.looks.push(user_look("user/2", "Mine 2", Some("x")));
    assert_eq!(unique_name("Mine", Some("x"), &builtins, &store, None), "Mine 3");
    assert_eq!(unique_name("Mine", Some("x"), &builtins, &store, Some("user/1")), "Mine", "renaming a look to its own name");
    let long = "n".repeat(MAX_NAME);
    store.looks.push(user_look("user/3", &long, None));
    let next = unique_name(&long, None, &builtins, &store, None);
    assert_eq!(next.chars().count(), MAX_NAME, "the suffix fits inside the name limit");
    assert!(next.ends_with(" 2"));
    assert_eq!(clean_name("  a\tb\n "), Some("ab".into()));
    assert_eq!(clean_name(" \t"), None);
}

/// A single-effect `.ecpreset` document.
fn preset_doc(name: &str) -> Value {
    let spec = effectcraft_effects::find(BLUR).unwrap();
    let mut next = 1;
    let g = effectcraft_effects::instantiate(spec, &mut effectcraft_project::build::Ids(&mut next), spec.name, EXPORT_SIZE);
    json!({PRESET_TAG: 1, "name": name, "effects": [g], "properties": []})
}

#[test]
fn single_effect_preset_files_become_looks_and_the_rest_are_skipped() {
    let files = vec![
        "dir/b.ecpreset".to_string(),
        "dir/A.ecpreset".to_string(),
        "dir/notes.txt".to_string(),
        "dir/unreadable.ecpreset".to_string(),
        "dir/garbled.ecpreset".to_string(),
        "dir/two.ecpreset".to_string(),
    ];
    let two = json!({PRESET_TAG: 1, "effects": [preset_doc("x")["effects"][0].clone(), preset_doc("y")["effects"][0].clone()], "properties": []});
    let read = |p: &str| -> Result<Vec<u8>, String> {
        match p {
            "dir/b.ecpreset" => Ok(preset_doc("Bee").to_string().into_bytes()),
            "dir/A.ecpreset" => Ok(preset_doc("").to_string().into_bytes()),
            "dir/garbled.ecpreset" => Ok(b"{ nope".to_vec()),
            "dir/two.ecpreset" => Ok(two.to_string().into_bytes()),
            other => Err(format!("cannot read {other}")),
        }
    };
    let looks = preset_file_looks(files, read);
    let got: Vec<(&str, &str)> = looks.iter().map(|l| (l.id.as_str(), l.name.as_str())).collect();
    assert_eq!(got, [("file/A", "A"), ("file/b", "Bee")], "sorted by file name, a nameless preset takes its file's stem");
    assert!(looks.iter().all(|l| l.source.read_only() && l.effect.as_deref() == Some(BLUR)));
}

#[test]
fn an_exported_look_imports_back_unchanged() {
    let l = Look { payload: json!({"params": [{"path": "blurriness", "value": {"Scalar": 7.0}}]}), ..user_look("user/9", "Round", Some(BLUR)) };
    let spec = effectcraft_effects::find(BLUR).unwrap();
    let doc = json!({PRESET_TAG: 1, "name": "Round", "effects": [group_for_export(spec, &l)], "properties": [], PRESET_LOOK_KEY: l.to_json()});
    let back = look_from_preset(&doc, "file/round", "round", Source::User).unwrap();
    assert_eq!((back.id.as_str(), back.name.as_str(), back.effect.as_deref()), ("file/round", "Round", Some(BLUR)));
    assert_eq!(back.params(), l.params());
    assert!(look_from_preset(&json!({"effects": []}), "i", "n", Source::User).is_err(), "not a preset");
}

#[test]
fn effect_spec_says_why_a_look_has_none() {
    assert_eq!(effect_spec(&user_look("u", "U", Some(BLUR))).unwrap().id, BLUR);
    let theme = Look { kind: LookKind::CaptionTheme, ..user_look("u", "U", None) };
    assert!(effect_spec(&theme).err().is_some_and(|e| e.contains("not an effect look")));
    assert!(effect_spec(&user_look("u", "U", None)).err().is_some_and(|e| e.contains("names no effect")));
    assert!(effect_spec(&user_look("u", "U", Some("ec.nope"))).err().is_some_and(|e| e.contains("unknown effect `ec.nope`")));
}

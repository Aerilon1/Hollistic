use std::collections::BTreeMap;

use super::*;

fn all_entries(nodes: &[MenuNode], path: &mut Vec<String>, out: &mut Vec<(Vec<String>, MenuEntry)>) {
    for n in nodes {
        match n {
            MenuNode::Item(e) => out.push((path.clone(), e.clone())),
            MenuNode::Separator | MenuNode::Dynamic { .. } => {}
            MenuNode::Submenu { label, children } => {
                path.push(label.clone());
                all_entries(children, path, out);
                path.pop();
            }
        }
    }
}

fn platform_entries(mac: bool) -> Vec<(Vec<String>, MenuEntry)> {
    let tree = parse(TREE, mac).unwrap();
    let mut out = vec![];
    all_entries(&tree, &mut vec![], &mut out);
    out
}

/// Guard the generated display tree, not command IDs, format tokens or dynamic user names.
#[test]
fn builtin_menu_labels_do_not_reintroduce_vendor_feature_names() {
    for mac in [true, false] {
        let entries = platform_entries(mac);
        for (path, entry) in &entries {
            for label in path.iter().chain(std::iter::once(&entry.label)) {
                let folded = label.to_lowercase();
                assert!(!folded.starts_with("cc "), "{label}");
                for mark in ["lumetri", "mercury", "mocha", "keylight"] {
                    assert!(!folded.contains(mark), "{label}");
                }
            }
        }
        let scopes = entries.iter().find(|(_, e)| e.command == "window.panel" && e.params["panel"] == "lumetriScopes").unwrap();
        assert_eq!(scopes.1.label, "Video Scopes");
    }
}

#[test]
fn top_level_order_is_the_editors() {
    let mac: Vec<String> =
        parse(TREE, true).unwrap().iter().filter_map(|n| if let MenuNode::Submenu { label, .. } = n { Some(label.clone()) } else { None }).collect();
    // Composition, Layer and Animation dissolved into Clip, Effects and AI.
    assert_eq!(mac, ["Hollistic", "File", "Edit", "Clip", "Effects", "AI", "View", "Window", "Help"]);
    let other: Vec<String> =
        parse(TREE, false).unwrap().iter().filter_map(|n| if let MenuNode::Submenu { label, .. } = n { Some(label.clone()) } else { None }).collect();
    assert_eq!(other, ["File", "Edit", "Clip", "Effects", "AI", "View", "Window", "Help"]);
    // The live bar is one of the two.
    assert!(top_level().len() == mac.len() || top_level().len() == other.len());
}

#[test]
fn every_menu_entry_resolves_to_a_registered_command() {
    for mac in [true, false] {
        for (path, e) in platform_entries(mac) {
            // Hollistic: the macOS application menu's Hide / Show commands exist only on macOS.
            if mac && !cfg!(target_os = "macos") && ["app.hide", "app.hideOthers", "app.showAll"].contains(&e.command.as_str()) {
                continue;
            }
            assert!(crate::commands::find(&e.command).is_some(), "{} ▸ {}: unknown command `{}`", path.join(" ▸ "), e.label, e.command);
            assert!(e.params.is_null() || e.params.is_object(), "{}: params must be an object", e.label);
        }
    }
}

#[test]
fn command_menu_paths_and_labels_agree_with_the_tree() {
    let entries = platform_entries(true);
    let mut by_cmd: BTreeMap<&str, Vec<&(Vec<String>, MenuEntry)>> = BTreeMap::new();
    for e in &entries {
        by_cmd.entry(e.1.command.as_str()).or_default().push(e);
    }
    for spec in crate::command_specs() {
        if spec.menu.is_empty() {
            continue;
        }
        let places = by_cmd.get(spec.id).unwrap_or_else(|| panic!("`{}` declares menu {:?} but is not in the menu tree", spec.id, spec.menu));
        assert!(
            places.iter().any(|(p, _)| p.iter().map(String::as_str).eq(spec.menu.iter().copied())),
            "`{}` declares menu {:?}; the tree has it at {:?}",
            spec.id,
            spec.menu,
            places.iter().map(|(p, _)| p.join(" ▸ ")).collect::<Vec<_>>()
        );
        for (p, e) in places {
            if e.params.is_null() && p.iter().map(String::as_str).eq(spec.menu.iter().copied()) {
                assert_eq!(e.label, spec.label, "label of `{}`", spec.id);
            }
        }
    }
}

#[test]
fn dialog_labels_use_ascii_ellipsis() {
    for (_, e) in platform_entries(true) {
        assert!(!e.label.contains('…'), "`{}` uses a Unicode ellipsis; AE's menus use \"...\"", e.label);
    }
}

#[test]
fn shortcuts_are_unambiguous() {
    // shortcut → (command, params) from command defaults and menu entries.
    let mut seen: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut add = |sc: &str, id: &str, params: String| {
        if sc == "Num*" {
            return;
        }
        if let Some(prev) = seen.get(sc) {
            assert_eq!(prev, &(id.to_string(), params.clone()), "shortcut {sc} is bound twice");
        } else {
            seen.insert(sc.to_string(), (id.to_string(), params));
        }
    };
    for (_, e) in platform_entries(true) {
        if let Some(sc) = &e.shortcut {
            add(sc, &e.command, e.params.to_string());
        }
    }
    for c in crate::command_specs() {
        // Defaults of commands whose menu entries bind params are carried by the entries.
        if let Some(sc) = c.shortcut
            && !platform_entries(true).iter().any(|(_, e)| e.command == c.id && !e.params.is_null())
        {
            add(sc, c.id, "null".into());
        }
    }
}

#[test]
fn menus_cover_the_editors_structure() {
    let entries = platform_entries(true);
    let count = |m: &str| entries.iter().filter(|(p, _)| p[0] == m).count();
    // Floors (lite §6; the Effects menu's effect list not counted).
    assert!(count("File") >= 45, "File {}", count("File"));
    assert!(count("Edit") >= 45, "Edit {}", count("Edit"));
    assert!(count("Clip") >= 250, "Clip {}", count("Clip"));
    assert!(count("AI") >= 25, "AI {}", count("AI"));
    assert!(count("View") >= 40, "View {}", count("View"));
    assert!(count("Window") >= 30, "Window {}", count("Window")); // 5 workspaces, merged panels; §10: no AI Engine
    for gone in ["Composition", "Layer", "Animation", "Effect"] {
        assert_eq!(count(gone), 0, "{gone} is no menu any more");
    }
    // 38 blending modes + next/previous.
    let modes = entries.iter().filter(|(p, e)| p.last().map(String::as_str) == Some("Blending Mode") && e.command == "layer.setBlendMode").count();
    assert_eq!(modes, 38);
    // 16 label colours + None.
    let labels = entries.iter().filter(|(_, e)| e.command == "edit.label").count();
    assert_eq!(labels, 17);
}

#[test]
fn checked_reflects_layer_state() {
    let mut s = crate::Session::default();
    s.execute("comp.new", serde_json::json!({"width": 320, "height": 180})).unwrap();
    s.execute("layer.newSolid", serde_json::json!({})).unwrap();
    s.execute("layer.setBlendMode", serde_json::json!({"mode": "Screen"})).unwrap();
    assert_eq!(checked(&s, "layer.setBlendMode", &serde_json::json!({"mode": "Screen"})), Some(true));
    assert_eq!(checked(&s, "layer.setBlendMode", &serde_json::json!({"mode": "Normal"})), Some(false));
    assert_eq!(checked(&s, "layer.quality", &serde_json::json!({"quality": "best"})), Some(true));
    assert_eq!(checked(&s, "file.save", &serde_json::json!({})), None);
}

#[test]
fn closed_menu_opens_and_recloses_a_manual_shape() {
    use serde_json::json;
    let mut s = crate::Session::default();
    s.execute("comp.new", json!({"width": 320, "height": 180})).unwrap();
    let r = s
        .execute(
            "shape.newPath",
            json!({"vertices": [[0, 0], [100, 0], [100, 100]], "closed": true,
                "inTangents": [[0, -12], [-8, 0], [0, -6]], "outTangents": [[12, 0], [0, 8], [-6, 0]]}),
        )
        .unwrap();
    let lid = effectcraft_project::LayerId(r["layer"].as_u64().unwrap());
    let uid = r["path"].as_u64().unwrap();
    let path =
        |s: &crate::Session| s.active_comp().unwrap().layer(lid).unwrap().props.find_group(uid).unwrap().get("path").unwrap().value.as_path().unwrap().clone();
    let original = path(&s);
    for mac in [true, false] {
        let (_, entry) =
            platform_entries(mac).into_iter().find(|(p, e)| p.iter().map(String::as_str).eq(["Clip", "Mask and Shape Path"]) && e.label == "Closed").unwrap();
        assert!(s.is_enabled(&entry.command));
        assert_eq!(checked(&s, &entry.command, &entry.params), Some(true));
        s.execute(&entry.command, entry.params.clone()).unwrap();
        let mut opened = original.clone();
        opened.closed = false;
        assert_eq!(path(&s), opened);
        assert!(!effectcraft_path::to_kurbo(&path(&s)).elements().contains(&effectcraft_path::PathEl::ClosePath));
        assert_eq!(checked(&s, &entry.command, &entry.params), Some(false));
        s.execute("edit.undo", json!({})).unwrap();
        assert_eq!(path(&s), original);
        s.execute("edit.redo", json!({})).unwrap();
        assert_eq!(path(&s), opened);
        s.execute(&entry.command, entry.params).unwrap();
        assert_eq!(path(&s), original);
        assert!(effectcraft_path::to_kurbo(&path(&s)).elements().contains(&effectcraft_path::PathEl::ClosePath));
    }
}

/// `cargo test -p effectcraft-engine dump_specs -- --ignored --nocapture`: every command as TSV.
#[test]
#[ignore]
fn dump_specs() {
    for c in crate::command_specs() {
        eprintln!("SPEC\t{}\t{}\t{}\t{}\t{}", c.id, c.label, c.menu.join(" > "), c.shortcut.unwrap_or(""), c.params);
    }
}

#[test]
fn parse_rejects_bad_trees() {
    assert!(parse("File\n  Empty\n", true).is_err());
    assert!(parse("File\n   Odd | file.save\n", true).is_err());
    assert!(parse("File\n  Bad | file.save {nope}\n", true).is_err());
}

#[test]
fn m3_13_entries_follow_after_effects() {
    let find = |mac: bool, path: &[&str], label: &str| platform_entries(mac).into_iter().find(|(p, e)| p == path && e.label == label).map(|(_, e)| e);
    // Group / Ungroup Shapes sit with the path commands (lite §6).
    for mac in [true, false] {
        assert_eq!(find(mac, &["Clip", "Mask and Shape Path"], "Group Shapes").unwrap().shortcut.as_deref(), Some("Cmd+G"));
        assert_eq!(find(mac, &["Clip", "Mask and Shape Path"], "Ungroup Shapes").unwrap().shortcut.as_deref(), Some("Cmd+Shift+G"));
        // Window ▸ Learn.
        assert_eq!(find(mac, &["Window"], "Learn").unwrap().command, "help.inAppTutorials");
        assert_eq!(find(mac, &["Clip", "Transform"], "Center In View").unwrap().shortcut.as_deref(), Some("Cmd+Home"));
    }
    // "Show in Finder" names the platform's file browser.
    assert!(find(true, &["File"], "Show in Finder").is_some());
    let other = if cfg!(target_os = "windows") { "Show in Explorer" } else { "Show in File Manager" };
    for path in [&["File"][..], &["Clip", "Reveal"]] {
        assert!(find(false, path, other).is_some(), "{path:?}");
        assert!(find(false, path, "Show in Finder").is_none(), "{path:?}");
    }
    assert_eq!(platform_label("Reveal Layer Source in Project", false), "Reveal Layer Source in Project");
}

/// The clip commands, each with
/// its bound params and no shortcut of its own (the Edit-view keys come through `reroute`).
#[test]
fn the_clip_menu_lists_the_clip_commands() {
    for mac in [true, false] {
        let rows: Vec<MenuEntry> = platform_entries(mac).into_iter().filter(|(p, _)| p.first().map(String::as_str) == Some("Clip")).map(|(_, e)| e).collect();
        let row = |label: &str| rows.iter().find(|e| e.label == label).unwrap_or_else(|| panic!("no Clip row `{label}`"));
        for (label, command, params) in [
            ("Auto Crossfade", "sequence.toggleAutoCrossfade", serde_json::Value::Null),
            ("Delete Clip", "clip.delete", serde_json::Value::Null),
            ("Cut Clips", "clip.cut", serde_json::Value::Null),
            ("Copy Clips", "clip.copy", serde_json::Value::Null),
            ("Paste Clips", "clip.paste", serde_json::Value::Null),
            ("Duplicate Clips", "clip.duplicate", serde_json::Value::Null),
            ("Replace Clip with Project Selection", "clip.replace", serde_json::Value::Null),
            ("Mute Clip Audio", "clip.enable", serde_json::json!({"audio": true})),
            ("Hide Clip Video", "clip.enable", serde_json::json!({"audio": false})),
            ("Fade In", "clip.fade", serde_json::json!({"edge": "in", "length": 1})),
            ("Fade Out", "clip.fade", serde_json::json!({"edge": "out", "length": 1})),
            ("Add Dissolve", "clip.transition", serde_json::json!({"kind": "dissolve"})),
            ("Remove Transition", "clip.transition", serde_json::json!({"remove": true})),
            ("Nudge Clip Earlier", "clip.nudge", serde_json::json!({"frames": -1})),
            ("Nudge Clip Later", "clip.nudge", serde_json::json!({"frames": 1})),
            ("Clip Volume Up", "clip.gain", serde_json::json!({"delta": 1})),
            ("Clip Volume Down", "clip.gain", serde_json::json!({"delta": -1})),
            ("Shuttle Reverse", "playback.shuttle", serde_json::json!({"direction": "reverse"})),
            ("Shuttle Stop", "playback.shuttle", serde_json::json!({"direction": "stop"})),
            ("Shuttle Forward", "playback.shuttle", serde_json::json!({"direction": "forward"})),
        ] {
            let e = row(label);
            assert_eq!((e.command.as_str(), &e.params), (command, &params), "{label}");
            assert_eq!(e.shortcut, None, "{label} has no shortcut of its own");
        }
    }
}

/// The Clip menu holds the per-clip switches the layer timeline's rows had (Solo, Lock,
/// Guide), the AI menu gathers the AI features, and the renamed rows read in plain words.
#[test]
fn the_clip_and_ai_menus_hold_the_moved_rows() {
    let find = |path: &[&str], label: &str| platform_entries(false).into_iter().find(|(p, e)| p == path && e.label == label).map(|(_, e)| e);
    for (label, switch) in [("Solo", "solo"), ("Lock", "lock"), ("Guide Clip", "guide")] {
        let e = find(&["Clip"], label).unwrap_or_else(|| panic!("Clip ▸ {label}"));
        assert_eq!((e.command.as_str(), &e.params), ("layer.setSwitch", &serde_json::json!({"switch": switch})));
    }
    assert_eq!(find(&["Clip"], "Lock").unwrap().shortcut.as_deref(), Some("Cmd+L"));
    for (path, label, command) in [
        (&["AI"][..], "Auto Captions...", "captions.generate"),
        (&["AI"], "Clean Up Voice...", "audio.cleanUpVoiceDialog"),
        (&["AI"], "Split Scenes...", "edit.autoClipDialog"),
        (&["AI", "Cut Out"], "Real Life: Remove Background", "clip.removeBackground"),
        (&["AI", "Smooth Motion"], "AI", "layer.frameBlending"),
        (&["AI"], "Remove Object...", "clip.removeObject"),
        (&["AI"], "AI Add-ons...", "setup.addons"),
        (&["Help"], "AI Add-ons...", "setup.addons"),
        (&["File"], "Export...", "file.export"),
        (&["File"], "Import Filmora Project...", "file.importFilmora"),
        (&["File"], "Relink Missing Media...", "file.relinkFootage"),
        (&["File", "New"], "New Timeline...", "comp.new"),
        (&["Clip"], "Group into One Clip...", "layer.precompose"),
        (&["Clip"], "Clip Settings...", "layer.settings"),
        (&["Clip"], "Open in Clip Viewer", "layer.openLayer"),
        (&["Clip", "New"], "Color Clip...", "layer.newSolid"),
        (&["Clip", "New"], "Helper", "layer.newNull"),
        (&["Clip", "Use Clip Above as Mask"], "Clip Above", "layer.trackMatte"),
        (&["Clip"], "Record Voice-Over...", "audio.recordVoiceOver"),
        (&["File", "Record"], "Screen...", "record.screen"), // Hollistic
        (&["File", "Record"], "Webcam...", "record.webcam"),
        (&["Clip"], "Add Adjustment Layer", "clip.addAdjustment"),
    ] {
        assert_eq!(find(path, label).unwrap_or_else(|| panic!("{path:?} ▸ {label}")).command, command);
    }
    // One place each for the rows that had several.
    let places = |command: &str| platform_entries(false).iter().filter(|(_, e)| e.command == command && e.params.is_null()).count();
    for command in ["audio.cleanUpVoiceDialog", "audio.recordVoiceOver", "captions.generate", "app.keyboardShortcuts", "renderQueue.add", "anim.browsePresets"]
    {
        assert_eq!(places(command), 1, "{command}");
    }
}

/// The AI menu's Cut Out rows are the ones the clip menu and the tool's options bar show, each a
/// kind the command knows.
#[test]
fn the_cut_out_menu_shows_every_choice_once_the_same_everywhere() {
    use crate::commands::clip_actions as ca;
    let rows: Vec<(String, String)> = entries()
        .into_iter()
        .filter(|(path, e)| path == &["AI".to_string(), "Cut Out".to_string()] && e.command == "clip.removeBackground")
        .map(|(_, e)| (e.label.clone(), e.params["kind"].as_str().unwrap_or_default().to_string()))
        .collect();
    let want: Vec<(String, String)> = ca::CUT_OUT.iter().flat_map(|g| g.iter()).map(|r| (r.label.to_string(), r.kind.to_string())).collect();
    assert_eq!(rows, want);
}

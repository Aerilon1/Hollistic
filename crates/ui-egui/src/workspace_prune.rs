//! Drop panel names this build doesn't know from a `workspaces.json` before it is
//! deserialized. One unknown [`PanelKind`] (a panel of another build sharing the settings folder,
//! or a renamed fork panel) used to fail the whole parse: every saved layout was ignored and the
//! store stayed read-only for the session.
//!
//! Both file shapes are walked. Version 1 stored bare dock nodes (`Split` with
//! `a` / `b`); version 2 stores craft-ui `Workspace`s (`{layout: {root, floating}, hidden,
//! saved}`, `Split` with `first` / `second`, `Dock` columns of groups).

use serde_json::{Map, Value, json};

use crate::dock::PanelKind;

fn known(v: &Value) -> bool {
    serde_json::from_value::<PanelKind>(v.clone()).is_ok()
}

/// Keep the known panels of `panels[]` and move `active` to the same panel (or the nearest
/// index when the active one went). Returns the number dropped.
fn prune_list(obj: &mut Map<String, Value>) -> usize {
    let active = obj.get("active").and_then(Value::as_u64).unwrap_or(0) as usize;
    let Some(Value::Array(panels)) = obj.get_mut("panels") else { return 0 };
    let before = panels.len();
    let mut new_active = None;
    let mut kept = Vec::with_capacity(before);
    for (i, p) in panels.drain(..).enumerate() {
        if known(&p) {
            if i == active {
                new_active = Some(kept.len());
            }
            kept.push(p);
        }
    }
    let dropped = before - kept.len();
    let active = new_active.unwrap_or_else(|| active.min(kept.len().saturating_sub(1)));
    *panels = kept;
    if dropped > 0 {
        obj.insert("active".into(), json!(active));
    }
    dropped
}

/// Prune a dock node in place; `true` when nothing is left in it.
fn prune_node(node: &mut Value, dropped: &mut usize) -> bool {
    // Only a node emptied by dropping panels goes: an empty layout (every panel closed) stays.
    let before = *dropped;
    prune_inner(node, dropped) && *dropped > before
}

fn prune_inner(node: &mut Value, dropped: &mut usize) -> bool {
    let Some(obj) = node.as_object_mut() else { return false };
    if let Some(Value::Object(tabs)) = obj.get_mut("Tabs") {
        *dropped += prune_list(tabs);
        return tabs.get("panels").and_then(Value::as_array).is_some_and(Vec::is_empty);
    }
    if let Some(Value::Object(stack)) = obj.get_mut("Stack") {
        let Some(Value::Array(entries)) = stack.get_mut("entries") else { return false };
        entries.retain_mut(|e| {
            let Some(e) = e.as_object_mut() else { return true };
            // Files from before stacked frames held tabs name a single `panel`.
            if e.get("panel").is_some_and(|p| !p.is_null() && !known(p)) {
                e.remove("panel");
                *dropped += 1;
            }
            *dropped += prune_list(e);
            e.get("panel").is_some_and(|p| !p.is_null()) || e.get("panels").and_then(Value::as_array).is_some_and(|p| !p.is_empty())
        });
        return entries.is_empty();
    }
    if let Some(Value::Object(dock)) = obj.get_mut("Dock") {
        // A version-2 dock's columns of groups. Emptied groups and columns go;
        // the dock itself stays (craft-ui accepts a dock without columns).
        if let Some(Value::Array(columns)) = dock.get_mut("columns") {
            columns.retain_mut(|c| {
                let Some(Value::Array(groups)) = c.get_mut("groups") else { return true };
                groups.retain_mut(|g| keep_group(g, dropped));
                !groups.is_empty()
            });
        }
        return false;
    }
    if let Some(Value::Object(split)) = obj.get_mut("Split") {
        // Version 1 names the sides `a` / `b`, craft-ui's version 2 `first` / `second`.
        let (ka, kb) = if split.contains_key("first") { ("first", "second") } else { ("a", "b") };
        let a_empty = split.get_mut(ka).is_some_and(|a| prune_node(a, dropped));
        let b_empty = split.get_mut(kb).is_some_and(|b| prune_node(b, dropped));
        // An emptied side collapses into the other one.
        let keep = match (a_empty, b_empty) {
            (true, true) => return true,
            (true, false) => split.remove(kb),
            (false, true) => split.remove(ka),
            (false, false) => return false,
        };
        if let Some(keep) = keep {
            *node = keep;
        }
    }
    false
}

fn prune_root(node: &mut Value, dropped: &mut usize) {
    if prune_node(node, dropped) {
        *node = json!({ "Tabs": { "panels": [], "active": 0 } });
    }
}

/// Prune a `{panels, active}` group; `false` when it has no panels left.
fn keep_group(g: &mut Value, dropped: &mut usize) -> bool {
    let Some(g) = g.as_object_mut() else { return true };
    *dropped += prune_list(g);
    g.get("panels").and_then(Value::as_array).is_none_or(|p| !p.is_empty())
}

fn prune_floating(groups: &mut Value, dropped: &mut usize) {
    let Some(groups) = groups.as_array_mut() else { return };
    groups.retain_mut(|g| keep_group(g, dropped));
}

/// Prune a craft-ui floating window, in any of the shapes it reads (`{root}`,
/// `{groups}` or one group `{panels, active}`); `false` when its panels all went.
fn keep_window(w: &mut Value, dropped: &mut usize) -> bool {
    let Some(obj) = w.as_object_mut() else { return true };
    if let Some(root) = obj.get_mut("root") {
        return !prune_node(root, dropped);
    }
    if let Some(Value::Array(groups)) = obj.get_mut("groups") {
        let before = *dropped;
        groups.retain_mut(|g| keep_group(g, dropped));
        return !(groups.is_empty() && *dropped > before);
    }
    keep_group(w, dropped)
}

/// Prune a craft-ui `Layout` (`{root, floating}`); an emptied root becomes
/// `null`, craft-ui's empty layout.
fn prune_layout(layout: &mut Value, dropped: &mut usize) {
    let Some(obj) = layout.as_object_mut() else { return };
    if let Some(root) = obj.get_mut("root")
        && !root.is_null()
        && prune_node(root, dropped)
    {
        *root = Value::Null;
    }
    if let Some(Value::Array(windows)) = obj.get_mut("floating") {
        windows.retain_mut(|w| keep_window(w, dropped));
    }
}

/// A hidden panel's `[panel, location]` names only known panels: the panel, the
/// location's `anchor`, its `sibling` list and a `Tab { before }` placement.
fn hidden_known(entry: &Value) -> bool {
    let Some([panel, location]) = entry.as_array().map(Vec::as_slice) else { return true };
    let id_ok = |v: Option<&Value>| v.is_none_or(|v| v.is_null() || known(v));
    known(panel)
        && id_ok(location.get("anchor"))
        && id_ok(location.pointer("/placement/Tab/before"))
        && location.get("sibling").and_then(Value::as_array).is_none_or(|s| s.iter().all(known))
}

/// Prune a saved workspace: a craft-ui `Workspace` (version 2) or a bare dock node (version 1).
fn prune_workspace(ws: &mut Value, dropped: &mut usize) {
    let v2 = ws.as_object().is_some_and(|o| ["layout", "hidden", "saved"].iter().any(|k| o.contains_key(*k)));
    if !v2 {
        prune_root(ws, dropped);
        return;
    }
    let Some(obj) = ws.as_object_mut() else { return };
    for key in ["layout", "saved"] {
        if let Some(layout) = obj.get_mut(key) {
            prune_layout(layout, dropped);
        }
    }
    // A closed panel whose place names an unknown panel goes: reopening it uses its default place.
    if let Some(Value::Array(hidden)) = obj.get_mut("hidden") {
        let before = hidden.len();
        hidden.retain(hidden_known);
        *dropped += before - hidden.len();
    }
}

/// Remove unknown panel names from a workspaces file (current snapshots and the legacy
/// `{workspaces, floating}` record) and return how many were dropped.
pub(crate) fn drop_unknown_panels(value: &mut Value) -> usize {
    let mut dropped = 0;
    let Some(root) = value.as_object_mut() else { return 0 };
    if let Some(dock) = root.get_mut("dock") {
        prune_workspace(dock, &mut dropped);
    }
    for key in ["saved_workspaces", "workspaces"] {
        if let Some(Value::Object(map)) = root.get_mut(key) {
            for node in map.values_mut() {
                prune_workspace(node, &mut dropped);
            }
        }
    }
    match root.get_mut("floating") {
        Some(Value::Object(map)) => map.values_mut().for_each(|g| prune_floating(g, &mut dropped)),
        Some(list) => prune_floating(list, &mut dropped),
        None => {}
    }
    if let Some(Value::Object(map)) = root.get_mut("saved_floating") {
        map.values_mut().for_each(|g| prune_floating(g, &mut dropped));
    }
    if root.get("focused").is_some_and(|p| !known(p)) {
        root.insert("focused".into(), json!(PanelKind::Composition));
        dropped += 1;
    }
    if root.get("maximized").is_some_and(|p| !p.is_null() && !known(p)) {
        root.insert("maximized".into(), Value::Null);
        dropped += 1;
    }
    if let Some(Value::Array(windows)) = root.get_mut("panel_windows") {
        let before = windows.len();
        windows.retain(|w| w.get("panel").is_none_or(known));
        dropped += before - windows.len();
    }
    dropped
}

#[cfg(test)]
mod tests {
    use effectcraft_engine::config::{ConfigStore, MemoryConfig};
    use serde_json::{Value, json};

    use crate::dock::{PanelKind, WorkspaceExt};
    use crate::state::UiState;
    use crate::workspace_state::WorkspaceStore;

    /// A file naming a panel this build doesn't have loads its other panels and stays writable.
    /// (An earlier version's file, which the pruning sees before `workspace_state::legacy`
    /// migrates it to craft-ui's layouts.)
    #[test]
    fn workspace_state_drops_unknown_panels() {
        let unknown = json!("NoSuchPanel");
        let file = json!({
            "version": 1,
            "workspace": "Mine",
            "dock": { "Split": {
                "vertical": false,
                "size": { "Ratio": 0.5 },
                // An unknown tab before the active one.
                "a": { "Tabs": { "panels": [unknown.clone(), "Project", "Timeline"], "active": 2 } },
                "b": { "Split": {
                    "vertical": true,
                    "size": { "Ratio": 0.5 },
                    // A stack frame of it, and a whole tab group of it.
                    "a": { "Stack": { "entries": [
                        { "panels": ["Info"], "active": 0, "open": true },
                        { "panels": [unknown.clone()], "active": 0, "open": true },
                    ] } },
                    "b": { "Tabs": { "panels": [unknown.clone()], "active": 0 } },
                } },
            } },
            "floating": [
                { "panels": ["Preview"], "active": 0, "rect": [10.0, 10.0, 200.0, 100.0] },
                { "panels": [unknown.clone()], "active": 0, "rect": [0.0, 0.0, 100.0, 100.0] },
            ],
            "focused": unknown.clone(),
            "maximized": unknown.clone(),
            "saved_workspaces": { "Mine": { "Tabs": { "panels": [unknown.clone(), "Composition"], "active": 0 } } },
            "saved_floating": { "Mine": [{ "panels": [unknown.clone()], "active": 0, "rect": [0.0, 0.0, 100.0, 100.0] }] },
            "panel_windows": [{ "panel": unknown, "rect": [0.0, 0.0, 300.0, 200.0] }],
        });
        let config = MemoryConfig::default();
        config.write("workspaces.json", &file.to_string()).unwrap();
        let mut ui = UiState::default();
        let mut store = WorkspaceStore::load(Some(&config), &mut ui);
        assert!(store.error.is_none(), "{:?}", store.error);
        assert_eq!(ui.workspace, "Mine");
        // The emptied tab group collapsed its split; the active tab stayed on Timeline.
        assert_eq!(ui.dock.group_of(PanelKind::Timeline), vec![PanelKind::Project, PanelKind::Timeline]);
        assert!(ui.dock.is_visible(PanelKind::Timeline));
        assert_eq!(ui.dock.group_of(PanelKind::Info), vec![PanelKind::Info]);
        assert!(ui.dock.is_floating(PanelKind::Preview));
        assert_eq!(ui.dock.panels().len(), 4, "{:?}", ui.dock.panels());
        assert_eq!(ui.focused, PanelKind::Composition);
        assert_eq!(ui.maximized, None);
        assert!(ui.native_outer.is_empty());
        let mine = ui.saved_workspaces.get("Mine").map(|w| w.panels());
        assert_eq!(mine, Some(vec![PanelKind::Composition]));
        // Still writable.
        ui.focused = PanelKind::Project;
        store.save_now(Some(&config), &ui).unwrap();
        assert!(!config.read("workspaces.json").unwrap().contains("NoSuchPanel"));
    }

    /// The current (craft-ui, version 2) file with one unknown panel
    /// loads its other panels, in the dock, a user workspace, its floating windows and its saved
    /// arrangement, and stays writable.
    #[test]
    fn v2_file_with_an_unknown_panel_loads() {
        use PanelKind::{EffectControls, Project, Timeline};
        let config = MemoryConfig::default();
        let mut ui = UiState::default();
        let mut store = WorkspaceStore::load(Some(&config), &mut ui);
        assert!(store.error.is_none(), "{:?}", store.error);
        ui.focused = Timeline;
        // Project floats beside Effect Controls here; Effect Controls is closed with Project as its anchor.
        // (The Undocked Panels layout of earlier versions: the viewer docked, the rest floating.)
        use crate::dock::{Floating, Layout, PanelKind::*};
        let f = |id: u64, panels: &[PanelKind], rect: [f32; 4]| Floating::single(panels.to_vec(), 0, rect).with_id(id);
        let mut mine = crate::dock::Workspace::new(Layout {
            root: Some(crate::dock::tabs(&[Composition, Layer], 0)),
            floating: vec![
                f(1, &[Project, EffectControls], [24.0, 110.0, 320.0, 420.0]),
                f(2, &[Preview, Info, Audio], [1330.0, 110.0, 320.0, 300.0]),
                f(3, &[EffectsPresets, Character], [1330.0, 430.0, 320.0, 390.0]),
                f(4, &[Timeline], [24.0, 640.0, 1280.0, 340.0]),
            ],
        });
        mine.saved = Some(mine.layout.clone());
        mine.set_visible(EffectControls, false, None, crate::dock::permissions).unwrap();
        let place = mine.hidden.iter().find(|(p, _)| *p == EffectControls).map(|(_, l)| l.anchor);
        assert_eq!(place, Some(Some(Project)), "{:?}", mine.hidden);
        ui.saved_workspaces.insert("Mine".into(), mine.clone());
        store.save_now(Some(&config), &ui).unwrap();
        let text = config.read("workspaces.json").unwrap();
        assert!(text.contains("\"Project\""), "{text}");
        config.write("workspaces.json", &text.replace("\"Project\"", "\"NoSuchPanel\"")).unwrap();

        let mut ui2 = UiState::default();
        let mut store2 = WorkspaceStore::load(Some(&config), &mut ui2);
        assert!(store2.error.is_none(), "v2 file with one unknown panel failed to load: {:?}", store2.error);
        let without = |panels: Vec<PanelKind>| panels.into_iter().filter(|p| *p != Project).collect::<Vec<_>>();
        assert_eq!(ui2.dock.panels(), without(ui.dock.panels()));
        assert_eq!(ui2.focused, Timeline);
        let mine2 = ui2.saved_workspaces.get("Mine").cloned().unwrap();
        assert_eq!(mine2.panels(), without(mine.panels()));
        assert!(mine2.is_floating(Timeline));
        // Project's floating window held only Project once Effect Controls closed: it went.
        assert_eq!(mine2.layout.floating.len(), mine.layout.floating.len() - 1);
        let saved =
            |w: &crate::dock::Workspace| w.saved.as_ref().map(|s| s.floating.iter().map(|f| f.panels().copied().collect::<Vec<_>>()).collect::<Vec<_>>());
        let expected: Option<Vec<Vec<PanelKind>>> = saved(&mine).map(|ws| ws.into_iter().map(without).collect());
        assert_eq!(saved(&mine2), expected);
        // Effect Controls' place named the unknown panel, so it went: reopening uses its default place.
        assert!(mine2.hidden.iter().all(|(p, _)| *p != EffectControls), "{:?}", mine2.hidden);
        // Still writable (a save writes only a changed layout).
        ui2.focused = PanelKind::Info;
        store2.save_now(Some(&config), &ui2).unwrap();
        assert!(!config.read("workspaces.json").unwrap().contains("NoSuchPanel"));
    }

    /// The version-2 walk reaches dock columns, stacks, every floating-window
    /// shape, the saved arrangement and the closed panels' places.
    #[test]
    fn v2_prune_walks_docks_windows_saved_and_hidden_places() {
        let x = json!("NoSuchPanel");
        let rect = json!([0.0, 0.0, 100.0, 100.0]);
        let mut file = json!({
            "version": 2,
            "dock": {
                "version": 2,
                "layout": {
                    "root": { "Split": { "axis": "Horizontal", "size": { "Ratio": 0.5 },
                        "first": { "Dock": { "side": "Start", "columns": [
                            { "groups": [{ "panels": [x], "active": 0 }, { "panels": ["Info", x], "active": 1 }], "width": 200.0 },
                            { "groups": [{ "panels": [x], "active": 0 }], "width": 200.0 },
                        ] } },
                        "second": { "Split": { "axis": "Vertical", "size": { "Ratio": 0.5 },
                            "first": { "Stack": { "entries": [
                                { "panel": x, "open": true, "height": null },
                                { "panel": "Audio", "open": true, "height": null },
                            ] } },
                            "second": { "Tabs": { "panels": [x], "active": 0 } },
                        } },
                    } },
                    "floating": [
                        { "id": 1, "panels": [x], "active": 0, "rect": rect },
                        { "id": 2, "root": { "Tabs": { "panels": [x, "Preview"], "active": 0 } }, "rect": rect },
                        { "id": 3, "groups": [{ "panels": [x], "active": 0 }, { "panels": ["Character"], "active": 0 }], "rect": rect },
                    ],
                },
                "hidden": [
                    [x, { "anchor": "Info", "placement": { "Tab": { "before": null } } }],
                    ["Project", { "anchor": x, "placement": { "Split": "Left" } }],
                    ["Timeline", { "anchor": "Info", "placement": { "Tab": { "before": x } } }],
                    ["Paragraph", { "anchor": "Info", "placement": { "Split": "Left" }, "sibling": [x] }],
                    ["Tracker", { "anchor": "Info", "placement": { "Tab": { "before": null } }, "sibling": ["Audio"] }],
                ],
                "saved": { "root": { "Tabs": { "panels": [x], "active": 0 } }, "floating": [] },
                "locked": false,
            },
        });
        assert_eq!(super::drop_unknown_panels(&mut file), 13);
        let dock = &file["dock"];
        let expected_root = json!({ "Split": { "axis": "Horizontal", "size": { "Ratio": 0.5 },
            "first": { "Dock": { "side": "Start", "columns": [
                { "groups": [{ "panels": ["Info"], "active": 0 }], "width": 200.0 },
            ] } },
            "second": { "Stack": { "entries": [{ "panel": "Audio", "open": true, "height": null }] } },
        } });
        assert_eq!(dock["layout"]["root"], expected_root);
        let expected_floating = json!([
            { "id": 2, "root": { "Tabs": { "panels": ["Preview"], "active": 0 } }, "rect": rect },
            { "id": 3, "groups": [{ "panels": ["Character"], "active": 0 }], "rect": rect },
        ]);
        assert_eq!(dock["layout"]["floating"], expected_floating);
        let hidden: Vec<&Value> = dock["hidden"].as_array().unwrap().iter().map(|e| &e[0]).collect();
        assert_eq!(hidden, vec![&json!("Tracker")]);
        assert_eq!(dock["saved"]["root"], Value::Null);
    }

    /// A split collapsing next to a `Dock` (the dock moving up into its place, or
    /// left with no columns) still gives a layout craft-ui accepts.
    #[test]
    fn v2_prune_collapsing_next_to_a_dock_stays_valid() {
        let col = |p: &str| json!({ "groups": [{ "panels": [p], "active": 0 }], "width": 200.0 });
        let dock = |side: &str, cols: Vec<Value>| json!({ "Dock": { "side": side, "columns": cols } });
        let tabs = |p: &str| json!({ "Tabs": { "panels": [p], "active": 0 } });
        let split = |axis: &str, a: Value, b: Value| json!({ "Split": { "axis": axis, "size": { "Ratio": 0.5 }, "first": a, "second": b } });
        let roots = [
            // The inner split goes: the end dock moves up to the root's second side.
            split("Horizontal", dock("Start", vec![col("Info")]), split("Horizontal", tabs("NoSuchPanel"), dock("End", vec![col("Audio")]))),
            // The start dock moves up to the root's first side.
            split("Horizontal", split("Horizontal", dock("Start", vec![col("Info")]), tabs("NoSuchPanel")), tabs("Audio")),
            // Everything but the docks goes: two docks side by side, then a dock alone at the root.
            split("Horizontal", dock("Start", vec![col("Info")]), split("Horizontal", tabs("NoSuchPanel"), dock("End", vec![col("OtherPanel")]))),
            split("Horizontal", dock("Start", vec![col("NoSuchPanel")]), tabs("OtherPanel")),
            // A row of rows: the vertical split goes and the dock's split becomes the root.
            split("Vertical", tabs("NoSuchPanel"), split("Horizontal", dock("Start", vec![col("Info"), col("NoSuchPanel")]), tabs("Audio"))),
        ];
        for root in roots {
            let mut file =
                json!({ "dock": { "version": 2, "layout": { "root": root.clone(), "floating": [] }, "hidden": [], "saved": null, "locked": false } });
            assert!(super::drop_unknown_panels(&mut file) > 0, "{root}");
            let pruned = file["dock"].clone();
            let ws: crate::dock::Workspace = serde_json::from_value(pruned.clone()).unwrap_or_else(|e| panic!("{e}: {pruned}"));
            ws.validate().unwrap_or_else(|e| panic!("{e}: {root} -> {pruned}"));
            assert!(!pruned.to_string().contains("NoSuchPanel") && !pruned.to_string().contains("OtherPanel"), "{pruned}");
        }
    }
}

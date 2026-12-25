//! Keys of the Edit Timeline and Footage scopes.
//!
//! `menus::handle_shortcuts` asks [`run`] first: in a sequence's Edit view (Timeline or a viewer
//! focused, no text being edited) the pressed key is looked up in the "Edit Timeline" scope's own
//! bindings, and with the Footage panel focused in the "Footage" scope's. A hit runs the row's
//! command directly. Rows that mirror a Layer-view key (`Row::routed`) run only when the
//! Edit view's `reroute` (the Footage panel's `target`) would have sent that key's command to the
//! row's command, because that is where the conditions live (clips selected, the clipboard's
//! contents, keyframes selected…).
//!
//! No hit: the normal binding runs, except a command the scope reroutes ([`owned`]): its key
//! belongs to the scope's row, and the row no longer has it (rebound or removed), so nothing runs.
//! Menu-bar clicks and agents don't pass through here; `reroute` still serves them.

use effectcraft_engine::shortcuts::binding_key;
use effectcraft_engine::shortcuts_edit::{self, EDIT_SCOPE, FOOTAGE_SCOPE, Row};
use serde_json::{Value, json};

use crate::EffectcraftApp;
use crate::dock::PanelKind;
use crate::panels::{edit_timeline, trim_window};

/// The scope the pressed keys belong to now, if any.
fn active(app: &EffectcraftApp) -> Option<&'static str> {
    let focused = app.ui.focused;
    let viewer = matches!(focused, PanelKind::Composition | PanelKind::Viewer(_));
    if edit_timeline::edit_view(app) && (focused == PanelKind::Timeline || viewer) && app.session.state.text_edit.is_none() {
        Some(EDIT_SCOPE)
    } else if focused == PanelKind::Footage && app.session.state.footage_panel.is_some() {
        Some(FOOTAGE_SCOPE)
    } else {
        None
    }
}

/// What `scope`'s Layer-view / global key command `id` is sent to now (the command and its params).
fn rerouted(app: &EffectcraftApp, scope: &str, id: &str, params: &Value) -> Option<(String, Value)> {
    if scope == EDIT_SCOPE { edit_timeline::reroute(app, id, params) } else { trim_window::target(app, id, params).map(|(to, p)| (to.to_string(), p)) }
}

/// The command a row runs now: `None` when it is a routed row whose mirrors aren't sent to it.
fn resolve(app: &EffectcraftApp, row: &Row) -> Option<(String, Value)> {
    let want = binding_key(row.command, &row.params_value());
    if row.routed {
        let hit = row.mirrors.iter().filter_map(|m| rerouted(app, row.scope, m, &json!({}))).any(|(to, p)| binding_key(&to, &p) == want);
        if !hit {
            return None;
        }
    }
    let params = row.params_value();
    Some((row.command.to_string(), if params.is_null() { json!({}) } else { params }))
}

/// Whether the pressed `key` + `mods` is the key written as `shortcut`.
fn pressed(shortcut: &str, key: egui::Key, mods: egui::Modifiers) -> bool {
    let Some((m, k)) = crate::menus::parse_shortcut(shortcut) else { return false };
    (k == key || (m.shift && crate::menus::shifted_alias(k) == Some(key))) && crate::menus::mods_match(m, mods)
}

/// Run the active scope's row bound to the pressed key. `true`: a row ran (its error, if any, is
/// on the status line).
pub(crate) fn run(app: &mut EffectcraftApp, ctx: &egui::Context, key: egui::Key, mods: egui::Modifiers) -> bool {
    let Some(scope) = active(app) else { return false };
    // Backspace clears like Delete.
    let key = if key == egui::Key::Backspace && !mods.any() { egui::Key::Delete } else { key };
    let to_run: Vec<(String, Value)> = shortcuts_edit::bindings_in(app.session.shortcuts(), scope)
        .into_iter()
        .filter(|(sc, _)| !sc.starts_with("Physical+") && pressed(sc, key, mods))
        .filter_map(|(_, b)| shortcuts_edit::row_of(&b.key))
        .filter_map(|row| resolve(app, row))
        .take(1)
        .collect();
    let Some((id, params)) = to_run.into_iter().next() else { return false };
    if let Err(e) = crate::menus::invoke(app, ctx, &id, params) {
        app.ui.status = e;
    }
    true
}

/// Whether the key bound to the command `id` (+ `params`) belongs to the active scope: the scope
/// reroutes it to one of its rows. [`run`] found no row for the pressed key, so it does nothing.
pub(crate) fn owned(app: &EffectcraftApp, id: &str, params: &Value) -> bool {
    let Some(scope) = active(app) else { return false };
    let Some((to, p)) = rerouted(app, scope, id, params) else { return false };
    let want = binding_key(&to, &p);
    shortcuts_edit::ROWS.iter().any(|r| r.scope == scope && r.routed && binding_key(r.command, &r.params_value()) == want)
}

#[cfg(test)]
mod tests {
    use effectcraft_engine::Session;
    use effectcraft_engine::shortcuts::normalize;
    use effectcraft_engine::shortcuts_edit::{FOOTAGE_SCOPE, ROWS};

    use crate::EffectcraftApp;

    /// Hollistic: with the app's own commands too, the Premiere Pro and Filmora layouts name
    /// only real actions and add no conflict.
    #[test]
    fn built_in_layouts_add_no_conflicts_with_the_app_commands() {
        use effectcraft_engine::shortcuts::layouts;
        let conflicts = |app: &EffectcraftApp| -> std::collections::BTreeSet<(String, String, String)> {
            app.session.shortcuts().all_conflicts().into_iter().map(|(a, c)| (a, c.key, c.keys)).collect()
        };
        let mut app = EffectcraftApp::new(Session::default());
        let base = conflicts(&app);
        for l in layouts::all() {
            app.session.execute("shortcuts.preset", serde_json::json!({"op": "select", "name": l.name})).unwrap();
            for key in l.overrides.keys() {
                assert!(app.session.shortcuts().find(key).is_some(), "{}: `{key}` is not bindable", l.name);
            }
            let extra: Vec<_> = conflicts(&app).difference(&base).cloned().collect();
            assert!(extra.is_empty(), "{} adds conflicts: {extra:?}", l.name);
        }
    }

    /// Hollistic: with Premiere Pro style chosen, Ctrl+K splits the selected clip in the Edit
    /// view and S toggles snapping instead; with Filmora style, Ctrl+B splits.
    #[test]
    fn a_layouts_edit_keys_run_their_commands() {
        use effectcraft_engine::shortcuts::layouts;
        let mut s = Session::default();
        s.execute("project.setup", serde_json::json!({"name": "K", "width": 64, "height": 36, "frameRate": 30, "duration": 4, "kind": "sequence"})).unwrap();
        let a = s.execute("clip.addLayer", serde_json::json!({"kind": "solid", "lane": 0, "time": 0.0, "duration": 4.0})).unwrap();
        let a = a["layer"].as_u64().or_else(|| a["layers"][0].as_u64()).unwrap();
        s.execute("layer.select", serde_json::json!({"layers": [a]})).unwrap();
        s.execute("time.set", serde_json::json!({"time": 1.0})).unwrap();
        let mut app = EffectcraftApp::new(s);
        app.ui.focused = crate::dock::PanelKind::Timeline;
        let ctx = egui::Context::default();
        let clips = |app: &EffectcraftApp| app.session.active_comp().map_or(0, |c| c.layers.len());
        app.session.execute("shortcuts.preset", serde_json::json!({"op": "select", "name": layouts::PREMIERE})).unwrap();
        let snap = app.session.state.snapping;
        assert!(super::run(&mut app, &ctx, egui::Key::S, egui::Modifiers::NONE), "S is a row");
        assert_eq!(app.session.state.snapping, !snap, "S toggles snapping");
        assert_eq!(clips(&app), 1, "S doesn't split");
        assert!(super::run(&mut app, &ctx, egui::Key::K, egui::Modifiers::COMMAND));
        assert_eq!(clips(&app), 2, "Ctrl+K split the clip");
        app.session.execute("shortcuts.preset", serde_json::json!({"op": "select", "name": layouts::FILMORA})).unwrap();
        app.session.execute("time.set", serde_json::json!({"time": 2.0})).unwrap();
        let sel = app.session.active_comp().unwrap().layers.iter().map(|l| l.id.0).collect::<Vec<_>>();
        app.session.execute("layer.select", serde_json::json!({"layers": sel})).unwrap();
        assert!(super::run(&mut app, &ctx, egui::Key::B, egui::Modifiers::COMMAND));
        assert_eq!(clips(&app), 3, "Ctrl+B split");
    }

    /// The Footage scope's defaults are the keys the panel answers to today (those of the
    /// global commands `trim_window::keys` reroutes), as the Edit scope's are.
    #[test]
    fn footage_scope_defaults_match_today() {
        let app = EffectcraftApp::new(Session::default());
        let table = app.session.shortcuts();
        for r in ROWS.iter().filter(|r| r.scope == FOOTAGE_SCOPE) {
            let mut want: Vec<String> = vec![];
            for m in r.mirrors {
                let b = table.find(m).unwrap_or_else(|| panic!("{} mirrors {m}, which is not bindable", r.command));
                for k in table.keys.get(&b.key).into_iter().flatten() {
                    if !want.contains(k) {
                        want.push(k.clone());
                    }
                }
            }
            let have: Vec<String> = r.defaults.iter().filter_map(|d| normalize(d)).collect();
            assert_eq!(have, want, "{} {}: its default keys are those of {:?}", r.command, r.params, r.mirrors);
        }
    }
}

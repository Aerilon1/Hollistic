use super::*;
use crate::panels::dialogs::press_key;
use effectcraft_engine::shortcuts::DEFAULT_PRESET;
use egui::{Key, Modifiers};

fn new_app() -> (EffectcraftApp, egui::Context) {
    let app = EffectcraftApp::new(effectcraft_engine::Session::default());
    let ctx = egui::Context::default();
    crate::theme::install(&ctx, &app.tokens, crate::i18n::language(&app));
    (app, ctx)
}

fn frame(app: &mut EffectcraftApp, ctx: &egui::Context, events: Vec<egui::Event>) {
    app.auto.begin_frame();
    let input = egui::RawInput { events, screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(1600.0, 1000.0))), ..Default::default() };
    let mut out = ctx.run_ui(input, |ui| crate::panels::dialogs::show(app, ui.ctx()));
    out.textures_delta.clear();
}

fn settle(app: &mut EffectcraftApp, ctx: &egui::Context) {
    for _ in 0..3 {
        frame(app, ctx, vec![]);
    }
}

fn click(app: &mut EffectcraftApp, ctx: &egui::Context, id: &str) {
    let [x, y, w, h] = app.auto.find(id).unwrap_or_else(|| panic!("{id} is not on screen")).rect;
    let pos = pos2(x + w / 2.0, y + h / 2.0);
    let button = |pressed| egui::Event::PointerButton { pos, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    for event in [egui::Event::PointerMoved(pos), button(true), button(false)] {
        frame(app, ctx, vec![event]);
    }
    // Two more: the automation ids of the clicked frame age out.
    frame(app, ctx, vec![]);
    frame(app, ctx, vec![]);
}

fn key(key: Key, modifiers: Modifiers) -> egui::Event {
    egui::Event::Key { key, physical_key: None, pressed: true, repeat: false, modifiers }
}

fn keys_of(app: &EffectcraftApp, key: &str) -> Vec<String> {
    app.session.shortcuts().keys.get(key).cloned().unwrap_or_default()
}

fn listen_on(app: &mut EffectcraftApp, key: &str, replace: Option<&str>) {
    app.dialog_state.shortcuts.listen = Some(Listen::Bind { key: key.into(), replace: replace.map(str::to_string) });
}

#[test]
fn combo_text_round_trips_through_the_parser() {
    let cases = [(Modifiers::COMMAND | Modifiers::SHIFT, Key::K), (Modifiers::ALT, Key::OpenBracket), (Modifiers::NONE, Key::F9)];
    for (m, k) in cases {
        let txt = combo_text(m, k).unwrap();
        let (pm, pk) = crate::menus::parse_shortcut(&txt).unwrap();
        assert_eq!(pk, k, "{txt}");
        assert_eq!((pm.command, pm.alt, pm.shift), (m.command, m.alt, m.shift), "{txt}");
    }
    assert_eq!(split("Cmd+Shift+K"), ([false, true, false, true], "K".into()));
    assert_eq!(split("Cmd++"), ([false, true, false, false], "+".into()));
    for txt in ["+", "Cmd++", "Alt++"] {
        assert_eq!(crate::menus::parse_shortcut(txt).map(|(_, k)| k), Some(Key::Plus), "{txt}");
    }
    assert_eq!(split("F9"), ([false; 4], "F9".into()));
    assert_eq!(slug("Captions & AI"), "captions-ai");
    assert_eq!(slug("Advanced / layers"), "advanced-layers");
}

/// The window draws and registers every control: search, Find by Key, presets, categories,
/// filter chips, rows with their key caps, and the footer buttons.
#[test]
fn the_window_renders_and_registers_its_controls() {
    let (mut app, ctx) = new_app();
    open(&mut app);
    settle(&mut app, &ctx);
    for id in [
        "shortcuts.search",
        "shortcuts.findByKey",
        "shortcuts.preset",
        "shortcuts.presetMenu",
        "shortcuts.category.all",
        "shortcuts.category.playback",
        "shortcuts.category.clips",
        "shortcuts.category.captions-ai",
        "shortcuts.category.advanced-layers",
        "shortcuts.filter.all",
        "shortcuts.filter.assigned",
        "shortcuts.filter.unassigned",
        "shortcuts.filter.changed",
        "shortcuts.filter.conflicts",
        "shortcuts.row.0",
        "shortcuts.row.0.add",
        "shortcuts.import",
        "shortcuts.export",
        "shortcuts.resetAll",
        "shortcuts.close",
    ] {
        assert!(app.auto.find(id).is_some(), "{id} is not registered");
    }
    // A category narrows the list and offers Reset category.
    click(&mut app, &ctx, "shortcuts.category.tools");
    assert_eq!(app.dialog_state.shortcuts.category.as_deref(), Some("Tools"));
    assert!(app.auto.find("shortcuts.resetCategory").is_some());
    let first = app.auto.find("shortcuts.row.0").expect("a tool row").label.clone();
    assert!(first.contains("Tool"), "{first}");
    // Every action can be listed: the All chip with no search shows them all.
    click(&mut app, &ctx, "shortcuts.category.all");
    let total = app.session.shortcuts().bindables.len();
    assert!(total > 500, "{total} actions");
}

/// Done stays inside the window on small screens.
#[test]
fn the_done_button_stays_inside_the_dialog_in_a_small_window() {
    let (mut app, ctx) = new_app();
    open(&mut app);
    for size in [vec2(1680.0, 1020.0), vec2(1280.0, 720.0)] {
        for _ in 0..3 {
            app.auto.begin_frame();
            let input = egui::RawInput { screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), size)), ..Default::default() };
            let mut out = ctx.run_ui(input, |ui| crate::panels::dialogs::show(&mut app, ui.ctx()));
            out.textures_delta.clear();
        }
        let [_, y, _, h] = app.auto.find("shortcuts.close").expect("Done button").rect;
        assert!(y + h <= size.y - 24.0 - 18.0 + 0.5, "Done ends at {} in a {size:?} window", y + h);
    }
}

/// Clicking + listens; the pressed keys become a second key; the key's typed text does not land
/// in the search box.
#[test]
fn clicking_add_then_pressing_keys_adds_a_binding() {
    let (mut app, ctx) = new_app();
    open(&mut app);
    // Only Save's row: Find by Key for Cmd+S.
    app.dialog_state.shortcuts.by_key = Some("Cmd+S".into());
    settle(&mut app, &ctx);
    let row = app.auto.find("shortcuts.row.0").expect("Save's row").label.clone();
    assert_eq!(row, "Save");
    click(&mut app, &ctx, "shortcuts.row.0.add");
    assert!(recording(&app));
    frame(&mut app, &ctx, vec![key(Key::F7, Modifiers::ALT | Modifiers::SHIFT), egui::Event::Text("x".into())]);
    frame(&mut app, &ctx, vec![]);
    assert!(!recording(&app));
    assert_eq!(keys_of(&app, "file.save"), vec!["Cmd+S", "Alt+Shift+F7"]);
    assert!(app.dialog_state.shortcuts.query.is_empty(), "the search box did not type the key");
    // The menus show the user's key too.
    assert_eq!(app.session.shortcuts().shortcut_of("file.save", &Value::Null), Some("Cmd+S"));
    // Clicking a key cap replaces that key; Backspace removes it.
    app.dialog_state.shortcuts.by_key = None;
    listen_on(&mut app, "file.save", Some("Cmd+S"));
    press_key(&mut app, &ctx, Key::F8, Modifiers::ALT);
    assert_eq!(keys_of(&app, "file.save"), vec!["Alt+F8", "Alt+Shift+F7"]);
    listen_on(&mut app, "file.save", Some("Alt+F8"));
    press_key(&mut app, &ctx, Key::Backspace, Modifiers::NONE);
    assert_eq!(keys_of(&app, "file.save"), vec!["Alt+Shift+F7"]);
    // Backspace while adding clears every key; Esc cancels.
    listen_on(&mut app, "file.save", None);
    press_key(&mut app, &ctx, Key::Escape, Modifiers::NONE);
    assert!(!recording(&app) && app.dialog == Some(Dialog::Shortcuts));
    assert_eq!(keys_of(&app, "file.save"), vec!["Alt+Shift+F7"]);
    listen_on(&mut app, "file.save", None);
    press_key(&mut app, &ctx, Key::Delete, Modifiers::NONE);
    assert!(keys_of(&app, "file.save").is_empty());
    // Reset this action.
    app.dialog_state.shortcuts.selected = Some("file.save".into());
    app.dialog_state.shortcuts.by_key = None;
    app.dialog_state.shortcuts.query = "Save".into();
    settle(&mut app, &ctx);
    click(&mut app, &ctx, "shortcuts.resetCommand");
    assert_eq!(keys_of(&app, "file.save"), vec!["Cmd+S"]);
}

/// A key another action uses asks: Cancel keeps both as they were, Swap trades, Replace takes it.
#[test]
fn a_used_key_offers_swap_replace_or_cancel() {
    let (mut app, ctx) = new_app();
    open(&mut app);
    settle(&mut app, &ctx);
    listen_on(&mut app, "file.save", Some("Cmd+S"));
    press_key(&mut app, &ctx, Key::Z, Modifiers::COMMAND);
    let c = app.dialog_state.shortcuts.conflict.clone().expect("asks first");
    // Hollistic: the other action by its menu path.
    assert_eq!((c.new.as_str(), c.with.clone()), ("Cmd+Z", vec!["Edit ▸ Undo".to_string()]));
    assert!(confirming(&app));
    settle(&mut app, &ctx);
    assert!(app.auto.find("shortcuts.conflict.swap").is_some());
    // Escape is Cancel and leaves the window open.
    press_key(&mut app, &ctx, Key::Escape, Modifiers::NONE);
    assert!(app.dialog_state.shortcuts.conflict.is_none() && app.dialog == Some(Dialog::Shortcuts));
    assert_eq!(keys_of(&app, "file.save"), vec!["Cmd+S"]);
    // Swap.
    listen_on(&mut app, "file.save", Some("Cmd+S"));
    press_key(&mut app, &ctx, Key::Z, Modifiers::COMMAND);
    settle(&mut app, &ctx);
    click(&mut app, &ctx, "shortcuts.conflict.swap");
    assert_eq!(keys_of(&app, "file.save"), vec!["Cmd+Z"]);
    assert!(keys_of(&app, "edit.undo").contains(&"Cmd+S".to_string()));
    // Replace: Undo takes Cmd+Z back as an extra key and Save loses it.
    listen_on(&mut app, "edit.undo", None);
    press_key(&mut app, &ctx, Key::Z, Modifiers::COMMAND);
    settle(&mut app, &ctx);
    click(&mut app, &ctx, "shortcuts.conflict.replace");
    assert!(keys_of(&app, "edit.undo").contains(&"Cmd+Z".to_string()));
    assert!(keys_of(&app, "file.save").is_empty());
    // The Conflicts chip and Reset all (which asks first).
    click(&mut app, &ctx, "shortcuts.resetAll");
    assert!(app.dialog_state.shortcuts.confirm_reset_all && confirming(&app));
    click(&mut app, &ctx, "dialog.resetShortcuts.cancel");
    assert!(keys_of(&app, "file.save").is_empty(), "Cancel keeps the changes");
    click(&mut app, &ctx, "shortcuts.resetAll");
    click(&mut app, &ctx, "dialog.resetShortcuts.reset");
    assert_eq!(keys_of(&app, "file.save"), vec!["Cmd+S"]);
    assert_eq!(keys_of(&app, "edit.undo"), vec!["Cmd+Z"]);
}

/// Find by Key, then pressing keys, lists the actions using them; typing `ctrl+s` does too.
#[test]
fn search_by_name_description_and_key() {
    let (mut app, ctx) = new_app();
    open(&mut app);
    settle(&mut app, &ctx);
    click(&mut app, &ctx, "shortcuts.findByKey");
    assert_eq!(app.dialog_state.shortcuts.listen, Some(Listen::FindKey));
    press_key(&mut app, &ctx, Key::S, Modifiers::COMMAND);
    assert_eq!(app.dialog_state.shortcuts.by_key.as_deref(), Some("Cmd+S"));
    settle(&mut app, &ctx);
    assert_eq!(app.auto.find("shortcuts.row.0").map(|r| r.label.clone()).as_deref(), Some("Save"));
    click(&mut app, &ctx, "shortcuts.clearKeyFilter");
    assert!(app.dialog_state.shortcuts.by_key.is_none());
    let first = |app: &mut EffectcraftApp, ctx: &egui::Context, q: &str| {
        app.dialog_state.shortcuts.query = q.into();
        settle(app, ctx);
        (0..400).filter_map(|i| app.auto.find(&format!("shortcuts.row.{i}")).map(|r| r.label.clone())).collect::<Vec<_>>()
    };
    let by_key = first(&mut app, &ctx, if cfg!(target_os = "macos") { "cmd+s" } else { "ctrl+s" });
    assert!(by_key.contains(&"Save".to_string()), "{by_key:?}");
    let by_name = first(&mut app, &ctx, "split clip");
    assert!(by_name.iter().any(|l| l.contains("Split Clip")), "{by_name:?}");
    let by_words = first(&mut app, &ctx, "filler words");
    assert!(by_words.iter().any(|l| l.contains("Filler")), "{by_words:?}");
    let by_explanation = first(&mut app, &ctx, "background noise");
    assert!(by_explanation.iter().any(|l| l.contains("Isolate Voice")), "{by_explanation:?}");
}

/// Enter listens on the selected row (and is recorded while listening); with no row selected it
/// closes the window, like Done.
#[test]
fn enter_listens_on_the_selected_row_or_closes() {
    let (mut app, ctx) = new_app();
    open(&mut app);
    settle(&mut app, &ctx);
    // Arrow keys select.
    press_key(&mut app, &ctx, Key::ArrowDown, Modifiers::NONE);
    let first = app.dialog_state.shortcuts.selected.clone().expect("Down selects the first row");
    press_key(&mut app, &ctx, Key::ArrowDown, Modifiers::NONE);
    assert_ne!(app.dialog_state.shortcuts.selected.as_ref(), Some(&first));
    press_key(&mut app, &ctx, Key::ArrowUp, Modifiers::NONE);
    assert_eq!(app.dialog_state.shortcuts.selected.as_ref(), Some(&first));
    press_key(&mut app, &ctx, Key::Enter, Modifiers::NONE);
    assert!(recording(&app) && app.dialog == Some(Dialog::Shortcuts));
    press_key(&mut app, &ctx, Key::Escape, Modifiers::NONE);
    assert!(!recording(&app) && app.dialog == Some(Dialog::Shortcuts));
    // Renaming a preset: Enter belongs to the name field.
    app.dialog_state.shortcuts.selected = None;
    app.dialog_state.shortcuts.rename = Some("Mine".into());
    press_key(&mut app, &ctx, Key::Enter, Modifiers::NONE);
    assert_eq!(app.dialog, Some(Dialog::Shortcuts));
    app.dialog_state.shortcuts.rename = None;
    frame(&mut app, &ctx, vec![]);
    press_key(&mut app, &ctx, Key::Enter, Modifiers::NONE);
    assert_eq!(app.dialog, None);
}

#[test]
fn deleting_a_preset_asks_first() {
    let (mut app, ctx) = new_app();
    app.session.execute("shortcuts.preset", json!({"op": "duplicate", "from": DEFAULT_PRESET, "name": "Mine"})).unwrap();
    app.session.execute("shortcuts.preset", json!({"op": "select", "name": "Mine"})).unwrap();
    let has = |app: &EffectcraftApp| app.session.keymaps.names().iter().any(|n| n == "Mine");
    open(&mut app);
    settle(&mut app, &ctx);
    assert!(app.auto.find("dialog.deletePreset.delete").is_none());
    click(&mut app, &ctx, "shortcuts.presetMenu");
    click(&mut app, &ctx, "shortcuts.delete");
    assert!(has(&app) && confirming(&app), "the click only asks");
    click(&mut app, &ctx, "dialog.deletePreset.cancel");
    assert!(has(&app) && app.auto.find("dialog.deletePreset.delete").is_none(), "Cancel keeps the preset");
    assert_eq!(app.dialog, Some(Dialog::Shortcuts), "the editor stays open");
    app.dialog_state.shortcuts.confirm_delete = Some("Mine".into());
    settle(&mut app, &ctx);
    click(&mut app, &ctx, "dialog.deletePreset.delete");
    assert!(!has(&app), "confirmed: the preset is gone");
    assert!(!confirming(&app) && app.dialog == Some(Dialog::Shortcuts));
    // Cmd+D is Delete; Enter is not.
    app.session.execute("shortcuts.preset", json!({"op": "duplicate", "from": DEFAULT_PRESET, "name": "Mine"})).unwrap();
    app.session.execute("shortcuts.preset", json!({"op": "select", "name": "Mine"})).unwrap();
    app.dialog_state.shortcuts.confirm_delete = Some("Mine".into());
    press_key(&mut app, &ctx, Key::Enter, Modifiers::NONE);
    assert!(has(&app) && confirming(&app));
    press_key(&mut app, &ctx, Key::D, Modifiers::COMMAND);
    assert!(!has(&app) && !confirming(&app));
}

/// Every action the app lists (engine commands, menu entries, the frontend's tools and keys)
/// explains itself, and the hand-written table names only actions that exist (or that another
/// change adds: `PENDING_IDS`).
#[test]
fn every_action_explains_itself_and_the_table_has_no_unknown_ids() {
    let (app, _) = new_app();
    let t = app.session.shortcuts();
    for b in &t.bindables {
        let e = help::explain(b);
        assert!(!e.trim().is_empty(), "{} has no explanation", b.key);
        assert!(!e.contains('{'), "{}: {e}", b.key);
    }
    let ids: HashSet<String> =
        effectcraft_engine::command_specs().iter().map(|c| c.id.to_string()).chain(t.bindables.iter().map(|b| b.command.clone())).collect();
    let keys: HashSet<String> = t.bindables.iter().map(|b| effectcraft_engine::shortcuts::binding_key(&b.command, &b.params)).collect();
    let unknown: Vec<&str> = help::DESCRIPTIONS
        .iter()
        .map(|(k, _)| *k)
        .filter(|k| !help::PENDING_IDS.contains(&help::key_id(k)))
        .filter(|k| if k.contains(' ') { !keys.contains(&help::canonical(k)) } else { !ids.contains(*k) })
        .collect();
    assert!(unknown.is_empty(), "unknown ids in the description table: {unknown:?}");
}

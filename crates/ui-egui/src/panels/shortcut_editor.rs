//! Edit ▸ Keyboard Shortcuts: a friendly editor for the keys of every action.
//!
//! Top: a search box (by name, by what an action does, or by key: type `ctrl+k`, or press
//! Find by Key and then the keys) and the preset menu. Left: categories in plain words. Middle:
//! filter chips (All / Assigned / Unassigned / Changed by Me / Conflicts) and one row per action
//! with its keys as key caps; hovering a row explains in a sentence or two what the action does.
//! Click a key cap (or the + after them, or press Enter on the selected row) and press the new
//! keys: Esc cancels, Backspace or Delete removes. A key another action already uses in the same
//! place asks first: Swap, Replace or Cancel. Bottom: the selected action's explanation and
//! Reset, then Import / Export / Reset All and Done.
//!
//! All changes go through the `shortcuts.*` engine commands (so agents can do the same), apply
//! at once and are saved with the presets in the settings folder.
//!
//! Automation ids: `shortcuts.search`, `shortcuts.findByKey`, `shortcuts.clearKeyFilter`,
//! `shortcuts.preset`, `shortcuts.presetMenu` (`shortcuts.duplicate`, `shortcuts.rename`,
//! `shortcuts.delete`, `shortcuts.resetPreset`), `shortcuts.renameField`,
//! `shortcuts.category.<all|slug>`, `shortcuts.filter.<all|assigned|unassigned|changed|conflicts>`,
//! `shortcuts.row.<n>`, `shortcuts.row.<n>.key.<k>`, `shortcuts.row.<n>.remove.<k>`,
//! `shortcuts.row.<n>.add`, `shortcuts.resetCommand`, `shortcuts.resetCategory`,
//! `shortcuts.conflict.<swap|replace|cancel>`, `shortcuts.import`, `shortcuts.export`,
//! `shortcuts.resetAll` (asks first: `dialog.resetShortcuts.reset`, `dialog.resetShortcuts.cancel`),
//! `shortcuts.close`; Delete Preset asks with `dialog.deletePreset.delete` / `.cancel`.

use std::collections::{HashMap, HashSet};

use crate::i18n::{tr, tr_args};
use effectcraft_engine::shortcuts::help::{self, CATEGORIES};
use effectcraft_engine::shortcuts::{Bindable, OnConflict, ShortcutTable, is_builtin, normalize};
use egui::{Align2, Color32, Rect, RichText, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::{Value, json};

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

/// Which actions the list shows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Filter {
    #[default]
    All,
    Assigned,
    Unassigned,
    Changed,
    Conflicts,
}

const FILTERS: &[(Filter, &str, &str)] = &[
    (Filter::All, "all", "All"),
    (Filter::Assigned, "assigned", "Assigned"),
    (Filter::Unassigned, "unassigned", "Unassigned"),
    (Filter::Changed, "changed", "Changed by me"),
    (Filter::Conflicts, "conflicts", "Conflicts"),
];

/// What the next key press is for.
#[derive(Clone, Debug, PartialEq)]
pub enum Listen {
    /// A key for the action `key` (binding key): in place of `replace`, or added.
    Bind { key: String, replace: Option<String> },
    /// The search: show the actions using the pressed keys.
    FindKey,
}

/// A key another action already uses, waiting for Swap / Replace / Cancel.
#[derive(Clone, Debug, PartialEq)]
pub struct PendingConflict {
    /// The action getting the key (binding key).
    pub key: String,
    /// Its key the new one takes the place of.
    pub old: Option<String>,
    pub new: String,
    /// Labels of the actions using it.
    pub with: Vec<String>,
}

/// Editor state (in `DialogState`).
#[derive(Clone, Debug, Default)]
pub struct EditorState {
    pub query: String,
    /// Show only the actions using this key (Find by Key).
    pub by_key: Option<String>,
    /// Category of the left column (`None`: all actions).
    pub category: Option<String>,
    pub filter: Filter,
    /// Binding key of the selected action.
    pub selected: Option<String>,
    pub listen: Option<Listen>,
    pub conflict: Option<PendingConflict>,
    /// A short note after a change (shown in the footer).
    pub note: Option<String>,
    /// Rename field for the active preset.
    pub rename: Option<String>,
    /// The preset the Delete Preset prompt asks about.
    pub confirm_delete: Option<String>,
    /// Reset All asks first.
    pub confirm_reset_all: bool,
    /// Scroll the selected row into view (after moving with the arrow keys).
    pub reveal: bool,
    /// Explanations by binding key (worked out once per opening).
    explanations: HashMap<String, String>,
}

impl EditorState {
    /// `true` while the next key press is captured.
    pub fn recording(&self) -> bool {
        self.listen.is_some()
    }
}

pub fn open(app: &mut EffectcraftApp) {
    app.dialog_state.shortcuts = EditorState::default();
    // Scripts copied into the Scripts folder since the table was built are listed too.
    app.session.scripts_changed();
    app.dialog = Some(Dialog::Shortcuts);
}

/// `true` while the editor records keys (the dispatcher must not close the dialog on Escape).
pub fn recording(app: &EffectcraftApp) -> bool {
    app.dialog == Some(Dialog::Shortcuts) && app.dialog_state.shortcuts.recording()
}

/// Hollistic: an action as the user finds it: its menu path and name ("Effects ▸ Remove All"),
/// the name alone for an action outside the menus with no category.
pub fn action_path(b: &effectcraft_engine::shortcuts::Bindable) -> String {
    let path: Vec<&str> = b.path.iter().map(String::as_str).filter(|p| !p.is_empty()).collect();
    if path.is_empty() { b.label.clone() } else { format!("{} ▸ {}", path.join(" ▸ "), b.label) }
}

/// `true` while a question is open over the editor (Delete Preset, Reset All or a key clash) or a
/// preset is being renamed:
/// Escape answers it, not the editor.
pub fn confirming(app: &EffectcraftApp) -> bool {
    let st = &app.dialog_state.shortcuts;
    app.dialog == Some(Dialog::Shortcuts) && (st.confirm_delete.is_some() || st.confirm_reset_all || st.conflict.is_some() || st.rename.is_some())
}

/// Shortcut text of a key event (`Cmd+Shift+K`).
pub fn combo_text(m: egui::Modifiers, k: egui::Key) -> Option<String> {
    use egui::Key::*;
    let key = match k {
        Semicolon => ";",
        Quote => "'",
        Comma => ",",
        Period => ".",
        Slash => "/",
        Backslash => "\\",
        Equals => "=",
        Minus => "-",
        Backtick => "`",
        OpenBracket => "[",
        CloseBracket => "]",
        Plus => "+",
        Colon => ";",
        _ => k.name(),
    };
    let mut s = String::new();
    if cfg!(target_os = "macos") {
        if m.ctrl {
            s.push_str("Ctrl+");
        }
        if m.mac_cmd || m.command {
            s.push_str("Cmd+");
        }
    } else if m.ctrl || m.command {
        s.push_str("Cmd+");
    }
    if m.alt {
        s.push_str("Alt+");
    }
    if m.shift {
        s.push_str("Shift+");
    }
    if key == "+" {
        // `Cmd++` names the plus key.
        return normalize(&format!("{s}+"));
    }
    s.push_str(key);
    normalize(&s)
}

/// Split normalized shortcut text into (ctrl, cmd, alt, shift) and the key.
#[cfg(test)]
fn split(sc: &str) -> ([bool; 4], String) {
    let (head, key) = match sc.strip_suffix("++") {
        Some(h) => (h.to_string(), "+".to_string()),
        None if sc == "+" => (String::new(), "+".into()),
        None => match sc.rsplit_once('+') {
            Some((h, k)) => (h.to_string(), k.to_string()),
            None => (String::new(), sc.to_string()),
        },
    };
    let has = |m: &str| head.split('+').any(|p| p == m);
    ([has("Ctrl"), has("Cmd"), has("Alt"), has("Shift")], key)
}

/// A category name as an automation id part (`Captions & AI` → `captions-ai`).
fn slug(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    out.trim_end_matches('-').to_string()
}

/// The key captured this frame while listening: (modifiers, key). The frame's key and text
/// events are dropped so nothing else (the search box, the dispatcher) also acts on them.
fn capture(ctx: &egui::Context) -> Option<(egui::Modifiers, egui::Key)> {
    let got = ctx.input(|i| {
        i.events.iter().find_map(|e| match e {
            egui::Event::Key { key, pressed: true, modifiers, .. } => Some((*modifiers, *key)),
            _ => None,
        })
    });
    // The search field must not also type the key just recorded (Alt+R came out as `rAlt+R`).
    ctx.input_mut(|i| i.events.retain(|e| !matches!(e, egui::Event::Text(_) | egui::Event::Key { .. })));
    got
}

/// The keys of a row and of its default, and whether the user changed them.
fn changed(table: &ShortcutTable, b: &Bindable) -> bool {
    table.keys.get(&b.key).map(Vec::as_slice).unwrap_or_default() != b.defaults.as_slice()
}

/// `shortcuts.set` commands for an assignment plan.
fn plan_commands(plan: Vec<(Bindable, Vec<String>)>) -> Vec<(String, Value)> {
    plan.into_iter().map(|(b, keys)| ("shortcuts.set".to_string(), json!({"command": b.command, "params": b.params, "keys": keys}))).collect()
}

/// The `shortcuts.set` that gives `b` exactly `keys`.
fn set_keys(b: &Bindable, keys: &[String]) -> (String, Value) {
    ("shortcuts.set".into(), json!({"command": b.command, "params": b.params, "keys": keys}))
}

/// A key cap: the key text in a rounded box. Returns its rect.
fn key_cap(p: &egui::Painter, at: egui::Pos2, text: &str, t: &Tokens, fill: Color32, stroke: Color32, color: Color32) -> Rect {
    let galley = p.layout_no_wrap(text.to_string(), Tokens::ui(12.0), color);
    let r = Rect::from_min_size(pos2(at.x, at.y - 11.0), vec2(galley.size().x + 16.0, 22.0));
    p.rect_filled(r, 5.0, fill);
    p.rect_stroke(r, 5.0, Stroke::new(1.0, stroke), StrokeKind::Inside);
    // A thicker bottom edge, like a key.
    p.line_segment([pos2(r.min.x + 3.0, r.max.y - 0.5), pos2(r.max.x - 3.0, r.max.y - 0.5)], Stroke::new(1.5, t.separator));
    p.galley(pos2(r.min.x + 8.0, r.center().y - galley.size().y / 2.0), galley, color);
    r
}

/// Width a key cap needs.
fn cap_width(ctx: &egui::Context, text: &str) -> f32 {
    ctx.fonts_mut(|f| f.layout_no_wrap(text.to_string(), Tokens::ui(12.0), Color32::WHITE).size().x) + 16.0
}

/// The Keyboard Shortcuts window. The collected `shortcuts.*` commands run with the session
/// when the frame ends; Done (or Enter with no action selected) closes it.
pub fn show(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut st = std::mem::take(&mut app.dialog_state.shortcuts);
    let mut run: Vec<(String, Value)> = vec![];
    let mut close = false;
    let table = app.session.shortcuts().clone();
    if st.explanations.is_empty() {
        st.explanations = table.bindables.iter().map(|b| (b.key.clone(), help::explain(b))).collect();
    }
    let explain = |st: &EditorState, b: &Bindable| st.explanations.get(&b.key).cloned().unwrap_or_else(|| help::explain(b));

    // ---- the next key press, while listening
    if let Some(listen) = st.listen.clone()
        && let Some((m, k)) = capture(ctx)
    {
        st.listen = None;
        let bare = !(m.ctrl || m.command || m.alt || m.shift || m.mac_cmd);
        match listen {
            _ if k == egui::Key::Escape => {}
            Listen::FindKey => {
                if let Some(txt) = combo_text(m, k) {
                    st.by_key = Some(txt);
                    st.query.clear();
                }
            }
            Listen::Bind { key, replace } => {
                if let Some(b) = table.find(&key) {
                    let mine = table.keys.get(&b.key).cloned().unwrap_or_default();
                    if bare && matches!(k, egui::Key::Backspace | egui::Key::Delete) {
                        // Remove the key being changed, or every key when adding.
                        let rest: Vec<String> = match &replace {
                            Some(old) => mine.iter().filter(|x| *x != old).cloned().collect(),
                            None => vec![],
                        };
                        run.push(set_keys(b, &rest));
                        st.note = Some(tr_args("Removed the key from {}.", &[&b.label]).to_string());
                    } else if let Some(new) = combo_text(m, k) {
                        let clashes = table.clashes(b, &new);
                        if clashes.is_empty() {
                            match table.assign_plan(b, replace.as_deref(), &new, None) {
                                Ok(plan) => {
                                    run.extend(plan_commands(plan));
                                    let others: Vec<String> = table.conflicts(b, &new).into_iter().map(|c| c.label).collect();
                                    st.note = Some(if others.is_empty() {
                                        tr_args("{} now uses {}.", &[&b.label, &crate::menus::shortcut_text(&new)]).to_string()
                                    } else {
                                        tr_args(
                                            "{} also does something else in another panel; each works in its own place.",
                                            &[&crate::menus::shortcut_text(&new)],
                                        )
                                        .to_string()
                                    });
                                }
                                Err(e) => st.note = Some(e),
                            }
                        } else {
                            // Hollistic: the other action by its menu path ("Effects ▸ Remove All"), not
                            // its bare name ("Remove All" of what?).
                            let with = clashes.into_iter().map(|c| table.find(&c.key).map_or(c.label.clone(), action_path)).collect();
                            st.conflict = Some(PendingConflict { key: b.key.clone(), old: replace, new, with });
                        }
                    }
                }
            }
        }
    }

    // ---- the list the filters and the search leave
    let conflicted: HashSet<String> = table.all_conflicts().into_iter().flat_map(|(a, c)| [a, c.key]).collect();
    let q = st.query.trim().to_string();
    let passes_filter = |b: &Bindable| {
        let keys = table.keys.get(&b.key).map(Vec::as_slice).unwrap_or_default();
        match st.filter {
            Filter::All => true,
            Filter::Assigned => !keys.is_empty(),
            Filter::Unassigned => keys.is_empty(),
            Filter::Changed => changed(&table, b),
            Filter::Conflicts => conflicted.contains(&b.key),
        }
    };
    let searched: Vec<&Bindable> = table
        .bindables
        .iter()
        .filter(|b| passes_filter(b))
        .filter(|b| {
            let keys = table.keys.get(&b.key).cloned().unwrap_or_default();
            if let Some(k) = &st.by_key
                && !help::same_key_in(&keys, k)
            {
                return false;
            }
            if q.is_empty() {
                return true;
            }
            let shown: Vec<String> = keys.iter().map(|k| crate::menus::shortcut_text(k)).collect();
            help::matches(b, &keys, &shown, &explain(&st, b), &q)
        })
        .collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for b in &searched {
        *counts.entry(help::category(b)).or_default() += 1;
    }
    let rows: Vec<&Bindable> = searched.iter().copied().filter(|b| st.category.as_deref().is_none_or(|c| help::category(b) == c)).collect();

    // ---- keyboard: arrows move the selection, Enter listens on it (or closes with none)
    let idle = st.listen.is_none() && st.conflict.is_none() && st.confirm_delete.is_none() && !st.confirm_reset_all && st.rename.is_none();
    if idle && !egui::Popup::is_any_open(ctx) {
        let (up, down, enter) =
            ctx.input(|i| (i.key_pressed(egui::Key::ArrowUp), i.key_pressed(egui::Key::ArrowDown), i.modifiers.is_none() && i.key_pressed(egui::Key::Enter)));
        let at = st.selected.as_ref().and_then(|s| rows.iter().position(|b| b.key == *s));
        if (up || down) && !rows.is_empty() {
            let next = match (at, down) {
                (None, _) => 0,
                (Some(i), true) => (i + 1).min(rows.len() - 1),
                (Some(i), false) => i.saturating_sub(1),
            };
            st.selected = rows.get(next).map(|b| b.key.clone());
            st.reveal = true;
        }
        if enter {
            match at {
                Some(i) => {
                    if let Some(b) = rows.get(i) {
                        st.listen = Some(Listen::Bind { key: b.key.clone(), replace: None });
                    }
                }
                None => close = true,
            }
        }
    }

    let presets = app.session.keymaps.names();
    let active = app.session.keymaps.active.clone();
    super::dialogs::modal_fit(ctx, "Keyboard Shortcuts", vec2(1020.0, 720.0), t, |ui, height| {
        let top = ui.cursor().top();
        // ---- search + find by key + preset
        ui.horizontal(|ui| {
            let r = ui.add(
                egui::TextEdit::singleline(&mut st.query)
                    .hint_text(tr("Search by name, by what it does, or by key (ctrl+k)"))
                    .desired_width(420.0)
                    .min_size(vec2(0.0, 26.0)),
            );
            crate::widgets::focus_on_open(ui.ctx(), &r, &st.query);
            app.auto.add("shortcuts.search", r.rect, "Search");
            let finding = st.listen == Some(Listen::FindKey);
            let label = if finding { tr("Press keys…") } else { tr("Find by key") };
            let r = ui.add(egui::Button::selectable(finding, label).min_size(vec2(0.0, 26.0)));
            app.auto.add("shortcuts.findByKey", r.rect, "Find by key");
            let r = r.on_hover_text(tr("Press this, then press a key combination to see which action uses it."));
            if r.clicked() {
                st.listen = if finding { None } else { Some(Listen::FindKey) };
                st.conflict = None;
            }
            if let Some(k) = st.by_key.clone() {
                let r = ui.add(egui::Button::new(format!("{}  ✕", crate::menus::shortcut_text(&k))).fill(t.row_selected).min_size(vec2(0.0, 26.0)));
                app.auto.add("shortcuts.clearKeyFilter", r.rect, "Clear key filter");
                if r.on_hover_text(tr("Show all keys again")).clicked() {
                    st.by_key = None;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let custom = !is_builtin(&active); // Hollistic: the built-in layouts are read-only too
                let r = ui.menu_button("⋯", |ui| {
                    let b = ui.button(tr("Duplicate preset"));
                    app.auto.add("shortcuts.duplicate", b.rect, "Duplicate");
                    if b.clicked() {
                        run.push(("shortcuts.preset".into(), json!({"op": "duplicate", "from": active, "name": format!("{active} copy")})));
                        ui.close();
                    }
                    let b = ui.add_enabled(custom, egui::Button::new(tr("Rename preset...")));
                    app.auto.add("shortcuts.rename", b.rect, "Rename");
                    if b.clicked() {
                        st.rename = Some(active.clone());
                        ui.close();
                    }
                    let b = ui.add_enabled(custom, egui::Button::new(tr("Undo all my changes in this preset")));
                    app.auto.add("shortcuts.resetPreset", b.rect, "Reset Preset");
                    if b.clicked() {
                        st.confirm_reset_all = true;
                        ui.close();
                    }
                    // A deleted preset can't be brought back: Delete asks first (the prompt below).
                    let b = ui.add_enabled(custom, egui::Button::new(tr("Delete preset...")));
                    app.auto.add("shortcuts.delete", b.rect, "Delete");
                    if b.clicked() {
                        st.confirm_delete = Some(active.clone());
                        ui.close();
                    }
                });
                app.auto.add("shortcuts.presetMenu", r.response.rect, "Preset options");
                if let Some(name) = &mut st.rename {
                    let r = ui.add(egui::TextEdit::singleline(name).desired_width(150.0));
                    app.auto.add("shortcuts.renameField", r.rect, "New name");
                    if r.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                        run.push(("shortcuts.preset".into(), json!({"op": "rename", "name": active, "newName": name})));
                        st.rename = None;
                    } else if r.lost_focus() {
                        st.rename = None;
                    } else if !r.has_focus() {
                        r.request_focus();
                    }
                } else {
                    let r = craft_ui::ComboBox::from_id_salt("sc-preset").selected_text(&active).width(180.0).show_ui(ui, |ui| {
                        for n in &presets {
                            if ui.selectable_label(*n == active, n).clicked() {
                                run.push(("shortcuts.preset".into(), json!({"op": "select", "name": n})));
                            }
                        }
                    });
                    app.auto.add("shortcuts.preset", r.response.rect, "Preset");
                }
                ui.label(RichText::new(tr("Preset")).color(t.text_dim));
            });
        });
        ui.add_space(8.0);
        let footer = 96.0;
        let body_h = (height - (ui.cursor().top() - top) - footer).max(200.0);
        ui.allocate_ui_with_layout(vec2(ui.available_width(), body_h), egui::Layout::left_to_right(egui::Align::Min), |ui| {
            ui.set_height(body_h);
            // ---- categories
            ui.vertical(|ui| {
                ui.set_width(190.0);
                egui::ScrollArea::vertical().id_salt("sc-cats").max_height(body_h).auto_shrink([false, false]).show(ui, |ui| {
                    let item = |ui: &mut egui::Ui, app: &mut EffectcraftApp, name: Option<&str>, label: String, n: usize, st: &mut EditorState| {
                        let sel = st.category.as_deref() == name;
                        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), 28.0), Sense::click());
                        if sel {
                            ui.painter().rect_filled(r, 5.0, t.row_selected);
                        } else if resp.hovered() {
                            ui.painter().rect_filled(r, 5.0, t.hover);
                        }
                        let col = if sel { t.tab_text_active } else { t.text };
                        ui.painter().text(pos2(r.min.x + 10.0, r.center().y), Align2::LEFT_CENTER, label, Tokens::ui(12.5), col);
                        ui.painter().text(pos2(r.max.x - 8.0, r.center().y), Align2::RIGHT_CENTER, n.to_string(), Tokens::ui(11.0), t.text_faint);
                        app.auto.add(&format!("shortcuts.category.{}", name.map_or("all".to_string(), slug)), r, name.unwrap_or("All actions"));
                        if resp.clicked() {
                            st.category = name.map(str::to_string);
                        }
                    };
                    item(ui, app, None, tr("All actions").to_string(), searched.len(), &mut st);
                    ui.add_space(4.0);
                    for c in CATEGORIES {
                        item(ui, app, Some(*c), tr(c).to_string(), counts.get(c).copied().unwrap_or(0), &mut st);
                    }
                });
            });
            ui.add_space(8.0);
            // ---- chips + rows
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    for (f, id, label) in FILTERS {
                        let r = ui.add(egui::Button::selectable(st.filter == *f, tr(label)).corner_radius(12.0).min_size(vec2(0.0, 24.0)));
                        app.auto.add(&format!("shortcuts.filter.{id}"), r.rect, label);
                        if r.clicked() {
                            st.filter = *f;
                        }
                    }
                    if let Some(c) = st.category.clone() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let r = ui.button(tr("Reset category"));
                            app.auto.add("shortcuts.resetCategory", r.rect, "Reset category");
                            if r.on_hover_text(tr_args("Put every key in {} back to the default.", &[&tr(&c)])).clicked() {
                                for b in table.bindables.iter().filter(|b| help::category(b) == c && changed(&table, b)) {
                                    run.push(("shortcuts.reset".into(), json!({"command": b.command, "params": b.params})));
                                }
                                st.note = Some(tr_args("Every key in {} is back to the default.", &[&tr(&c)]).to_string());
                            }
                        });
                    }
                });
                ui.add_space(6.0);
                let row_h = 34.0;
                let list_h = (ui.available_height() - 4.0).max(row_h * 3.0);
                if rows.is_empty() {
                    ui.add_space(20.0);
                    ui.label(RichText::new(tr("Nothing matches. Try other words, or pick All.")).color(t.text_dim));
                    return;
                }
                let sel_index = st.selected.as_ref().and_then(|s| rows.iter().position(|b| b.key == *s));
                let mut area = egui::ScrollArea::vertical().id_salt("sc-rows").max_height(list_h).auto_shrink([false, false]);
                if st.reveal
                    && let Some(i) = sel_index
                {
                    // Keep the selected row in view: scroll so it sits a few rows from the top.
                    let y = (i as f32 * row_h - row_h * 3.0).max(0.0);
                    let cur = ui.ctx().data(|d| d.get_temp::<f32>(egui::Id::unique("sc-rows-offset"))).unwrap_or(0.0);
                    if (i as f32 * row_h) < cur || (i as f32 + 1.0) * row_h > cur + list_h {
                        area = area.vertical_scroll_offset(y);
                    }
                    st.reveal = false;
                }
                let out = area.show_rows(ui, row_h, rows.len(), |ui, range| {
                    for i in range {
                        let Some(b) = rows.get(i).copied() else { continue };
                        let keys = table.keys.get(&b.key).cloned().unwrap_or_default();
                        let (r, resp) = ui.allocate_exact_size(vec2(ui.available_width(), row_h), Sense::click());
                        let sel = st.selected.as_deref() == Some(b.key.as_str());
                        let p = ui.painter().clone();
                        if sel {
                            p.rect_filled(r.shrink2(vec2(0.0, 1.0)), 5.0, t.row_selected);
                        } else if resp.hovered() {
                            p.rect_filled(r.shrink2(vec2(0.0, 1.0)), 5.0, t.hover);
                        }
                        app.auto.add(&format!("shortcuts.row.{i}"), r, &b.label);
                        // Name (and a dot when changed).
                        let name_col = if sel { t.tab_text_active } else { t.text };
                        p.text(pos2(r.min.x + 12.0, r.center().y), Align2::LEFT_CENTER, &b.label, Tokens::ui(13.0), name_col);
                        if changed(&table, b) {
                            p.circle_filled(pos2(r.min.x + 5.0, r.center().y), 2.5, t.accent);
                        }
                        // Key caps, right-aligned: [cap][cap][+]
                        let listening = matches!(&st.listen, Some(Listen::Bind { key, .. }) if *key == b.key);
                        let shown: Vec<String> = keys.iter().map(|k| crate::menus::shortcut_text(k)).collect();
                        let mut x = r.max.x - 10.0;
                        // The + (add a key).
                        let add = Rect::from_center_size(pos2(x - 11.0, r.center().y), vec2(22.0, 22.0));
                        x = add.min.x - 6.0;
                        let add_resp = ui.interact(add, ui.scope_id().with(("sc-add", i)), Sense::click());
                        app.auto.add(&format!("shortcuts.row.{i}.add"), add, "Add a key");
                        if resp.hovered() || sel || add_resp.hovered() {
                            p.rect_stroke(add, 5.0, Stroke::new(1.0, if add_resp.hovered() { t.accent } else { t.field_border }), StrokeKind::Inside);
                            p.text(add.center(), Align2::CENTER_CENTER, "+", Tokens::ui(14.0), t.text_dim);
                        }
                        if add_resp.on_hover_text(tr("Add another key for this action")).clicked() {
                            st.listen = Some(Listen::Bind { key: b.key.clone(), replace: None });
                            st.selected = Some(b.key.clone());
                            st.conflict = None;
                        }
                        let pending_replace = match &st.listen {
                            Some(Listen::Bind { key, replace }) if *key == b.key => replace.clone(),
                            _ => None,
                        };
                        if listening && pending_replace.is_none() {
                            let w = cap_width(ui.ctx(), tr("Press the keys you want to use…"));
                            let cap = key_cap(&p, pos2(x - w, r.center().y), tr("Press the keys you want to use…"), t, t.field_bg, t.accent, t.tab_text_active);
                            x = cap.min.x - 6.0;
                        }
                        for (n, (k, s)) in keys.iter().zip(&shown).enumerate().rev() {
                            let replacing = pending_replace.as_deref() == Some(k.as_str());
                            let text = if replacing { tr("Press the keys you want to use…").to_string() } else { s.clone() };
                            let w = cap_width(ui.ctx(), &text);
                            let cap_rect = Rect::from_min_size(pos2(x - w, r.center().y - 11.0), vec2(w, 22.0));
                            let cap_resp = ui.interact(cap_rect, ui.scope_id().with(("sc-cap", i, n)), Sense::click());
                            let (fill, stroke) = if replacing {
                                (t.field_bg, t.accent)
                            } else if cap_resp.hovered() {
                                (t.hover, t.accent)
                            } else {
                                (t.field_bg, t.field_border)
                            };
                            key_cap(&p, cap_rect.min + vec2(0.0, 11.0), &text, t, fill, stroke, t.tab_text_active);
                            app.auto.add(&format!("shortcuts.row.{i}.key.{n}"), cap_rect, s);
                            // A small × on the hovered cap removes that key.
                            let x_rect = Rect::from_center_size(pos2(cap_rect.max.x - 1.0, cap_rect.min.y + 1.0), vec2(14.0, 14.0));
                            let x_resp = ui.interact(x_rect, ui.scope_id().with(("sc-x", i, n)), Sense::click());
                            app.auto.add(&format!("shortcuts.row.{i}.remove.{n}"), x_rect, "Remove this key");
                            if !replacing && (cap_resp.hovered() || x_resp.hovered()) {
                                p.circle_filled(x_rect.center(), 6.5, if x_resp.hovered() { t.danger } else { t.text_faint });
                                p.text(x_rect.center(), Align2::CENTER_CENTER, "×", Tokens::ui(10.0), Color32::WHITE);
                            }
                            if x_resp.on_hover_text(tr("Remove this key")).clicked() {
                                let rest: Vec<String> = keys.iter().filter(|x| *x != k).cloned().collect();
                                run.push(set_keys(b, &rest));
                                st.listen = None;
                            } else if cap_resp.on_hover_text(tr("Click, then press the new keys")).clicked() {
                                st.listen = Some(Listen::Bind { key: b.key.clone(), replace: Some(k.clone()) });
                                st.selected = Some(b.key.clone());
                                st.conflict = None;
                            }
                            x = cap_rect.min.x - 6.0;
                        }
                        if keys.is_empty() && !listening {
                            p.text(pos2(x, r.center().y), Align2::RIGHT_CENTER, tr("No key"), Tokens::ui(11.5), t.text_faint);
                        }
                        let explanation = explain(&st, b);
                        let resp = resp.on_hover_ui(|ui| {
                            ui.set_max_width(340.0);
                            ui.label(RichText::new(&b.label).strong());
                            ui.label(&explanation);
                        });
                        if resp.clicked() {
                            st.selected = Some(b.key.clone());
                        }
                        if resp.double_clicked() {
                            st.listen = Some(Listen::Bind { key: b.key.clone(), replace: None });
                        }
                    }
                });
                ui.ctx().data_mut(|d| d.insert_temp(egui::Id::unique("sc-rows-offset"), out.state.clamped_offset().y));
            });
        });
        ui.add_space(6.0);
        ui.separator();
        // ---- footer: the selected action, or the clash question, then the buttons
        ui.allocate_ui_with_layout(vec2(ui.available_width(), 44.0), egui::Layout::top_down(egui::Align::Min), |ui| {
            ui.set_min_height(44.0);
            if let Some(c) = st.conflict.clone() {
                let who = c.with.join(", ");
                // (wrapped: a long list of actions pushed the buttons out of the window)
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(conflict_text(&crate::menus::shortcut_text(&c.new), &c.with)).color(t.warning).strong());
                    let can_swap = c.old.as_ref().is_some_and(|o| *o != c.new);
                    let r = ui.add_enabled(can_swap, egui::Button::new(tr("Swap")));
                    app.auto.add("shortcuts.conflict.swap", r.rect, "Swap");
                    let tip = match &c.old {
                        Some(o) => tr_args("{} gets {} instead.", &[&who, &crate::menus::shortcut_text(o)]).to_string(),
                        None => tr("Swap works when you change an existing key.").to_string(),
                    };
                    let swap = r.on_hover_text(tip).clicked();
                    let r = ui.button(tr("Replace"));
                    app.auto.add("shortcuts.conflict.replace", r.rect, "Replace");
                    let replace = r.on_hover_text(tr_args("Take the key away from {}.", &[&who])).clicked();
                    let r = ui.button(tr("Cancel"));
                    app.auto.add("shortcuts.conflict.cancel", r.rect, "Cancel");
                    let cancel = r.clicked();
                    let on = if swap {
                        Some(OnConflict::Swap)
                    } else if replace {
                        Some(OnConflict::Replace)
                    } else {
                        None
                    };
                    if let Some(on) = on
                        && let Some(b) = table.find(&c.key)
                    {
                        match table.assign_plan(b, c.old.as_deref(), &c.new, Some(on)) {
                            Ok(plan) => {
                                run.extend(plan_commands(plan));
                                st.note = Some(tr_args("{} now uses {}.", &[&b.label, &crate::menus::shortcut_text(&c.new)]).to_string());
                            }
                            Err(e) => st.note = Some(e),
                        }
                        st.conflict = None;
                    } else if cancel {
                        st.conflict = None;
                    }
                });
            } else if let Some(b) = st.selected.as_ref().and_then(|k| table.find(k)) {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(&b.label).font(Tokens::semibold(13.0)).color(t.tab_text_active));
                    let r = ui.add_enabled(changed(&table, b), egui::Button::new(tr("Reset this action")));
                    app.auto.add("shortcuts.resetCommand", r.rect, "Reset this action");
                    let tip = if b.defaults.is_empty() {
                        tr("By default this action has no key.").to_string()
                    } else {
                        let d: Vec<String> = b.defaults.iter().map(|k| crate::menus::shortcut_text(k)).collect();
                        tr_args("Default: {}", &[&d.join(", ")]).to_string()
                    };
                    if r.on_hover_text(tip).clicked() {
                        run.push(("shortcuts.reset".into(), json!({"command": b.command, "params": b.params})));
                    }
                });
                ui.label(RichText::new(explain(&st, b)).color(t.text_dim));
            } else if let Some(n) = &st.note {
                ui.label(RichText::new(n).color(t.text_dim));
            } else {
                ui.label(RichText::new(tr("Click a key to change it, or + to add one. Hover over an action to see what it does.")).color(t.text_dim));
            }
            if st.listen.is_some() {
                ui.label(RichText::new(tr("Esc cancels. Backspace or Delete removes the key.")).color(t.text_faint).small());
            } else if st.conflict.is_none()
                && st.selected.is_some()
                && let Some(n) = &st.note
            {
                ui.label(RichText::new(n).color(t.text_faint).small());
            }
        });
        ui.horizontal(|ui| {
            let r = ui.button(tr("Import..."));
            app.auto.add("shortcuts.import", r.rect, "Import");
            if r.on_hover_text(tr("Load keys from a file someone shared with you.")).clicked()
                && let Some(p) = app.hooks.pick_files.as_ref().and_then(|f| f(&["json"]).into_iter().next())
            {
                run.push(("shortcuts.import".into(), json!({"path": p})));
            }
            let r = ui.button(tr("Export..."));
            app.auto.add("shortcuts.export", r.rect, "Export");
            if r.on_hover_text(tr("Save your keys to a small file, to back them up or share them.")).clicked()
                && let Some(p) = app.hooks.pick_save_file.as_ref().and_then(|f| f(&format!("{active}.json"), "json"))
            {
                run.push(("shortcuts.export".into(), json!({"preset": active, "path": p})));
            }
            let r = ui.button(tr("Reset all..."));
            app.auto.add("shortcuts.resetAll", r.rect, "Reset all");
            if r.on_hover_text(tr("Put every key back to the default.")).clicked() {
                st.confirm_reset_all = true;
            }
            ui.label(RichText::new(tr_args("{} of {} actions", &[&rows.len().to_string(), &table.bindables.len().to_string()])).color(t.text_faint));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = ui.add(egui::Button::new(RichText::new(tr("   Done   ")).color(Color32::WHITE)).fill(t.accent));
                app.auto.add("shortcuts.close", r.rect, "Done");
                close |= r.clicked();
            });
        });
    });
    // Escape stops renaming the preset.
    if st.rename.is_some() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        st.rename = None;
    }
    // Escape answers the clash question with Cancel.
    if st.conflict.is_some() && st.confirm_delete.is_none() && !st.confirm_reset_all && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        st.conflict = None;
    }
    // Reset All, over the editor.
    if st.confirm_reset_all {
        let mut answer: Option<bool> = None;
        super::dialogs::modal(ctx, "Reset All Shortcuts", vec2(460.0, 150.0), t, |ui| {
            ui.label(RichText::new(tr("Put every key back to the default?")).color(t.tab_text_active));
            ui.add_space(4.0);
            ui.label(RichText::new(tr("All your changes in this preset are lost. You can't undo this.")).color(t.text_dim).size(11.0));
            ui.add_space(18.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = ui.add(egui::Button::new(RichText::new(tr("  Reset all  ")).color(Color32::WHITE)).fill(t.danger));
                app.auto.add("dialog.resetShortcuts.reset", r.rect, "Reset all");
                if r.clicked() {
                    answer = Some(true);
                }
                let r = ui.button(tr("Cancel"));
                app.auto.add("dialog.resetShortcuts.cancel", r.rect, "Cancel");
                if r.clicked() {
                    answer = Some(false);
                }
            });
        });
        if answer.is_none() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            answer = Some(false);
        }
        if let Some(reset) = answer {
            st.confirm_reset_all = false;
            if reset {
                run.push(("shortcuts.reset".into(), json!({})));
                st.note = Some(tr("Every key is back to the default.").to_string());
            }
        }
    }
    // Delete Preset, over the editor.
    if let Some(name) = st.confirm_delete.clone() {
        let mut answer: Option<bool> = None;
        super::dialogs::modal(ctx, "Delete Preset", vec2(460.0, 150.0), t, |ui| {
            ui.label(RichText::new(format!("Delete the preset “{name}”?")).color(t.tab_text_active));
            ui.add_space(4.0);
            ui.label(RichText::new(tr("You can't undo this.")).color(t.text_dim).size(11.0));
            ui.add_space(18.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let r = ui.add(egui::Button::new(RichText::new(tr("  Delete  ")).color(Color32::WHITE)).fill(t.danger));
                app.auto.add("dialog.deletePreset.delete", r.rect, "Delete");
                if r.clicked() {
                    answer = Some(true);
                }
                let r = ui.button(tr("Cancel"));
                app.auto.add("dialog.deletePreset.cancel", r.rect, "Cancel");
                if r.clicked() {
                    answer = Some(false);
                }
            });
        });
        if answer.is_none() && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            answer = Some(false);
        }
        // Cmd+D (Ctrl elsewhere) is Delete.
        if answer.is_none() && super::dialogs::ui_command_key(ctx, egui::Key::D) {
            answer = Some(true);
        }
        if let Some(delete) = answer {
            st.confirm_delete = None;
            if delete {
                run.push(("shortcuts.preset".into(), json!({"op": "delete", "name": name})));
            }
        }
    }
    app.dialog_state.shortcuts = st;
    for (cmd, params) in run {
        if let Err(e) = app.session.execute(&cmd, params) {
            app.ui.status = e.to_string();
            app.dialog_state.shortcuts.note = Some(e.to_string());
        }
    }
    if close {
        app.dialog = None;
    }
}

#[cfg(test)]
mod tests;

/// Hollistic: "Ctrl+O is already used by File ▸ Open Project." (a menu item's "..." is
/// dropped before the sentence's full stop; it read "Open Project....").
pub fn conflict_text(key: &str, with: &[String]) -> String {
    let who: Vec<&str> = with.iter().map(|w| w.trim_end().trim_end_matches("...").trim_end_matches('…')).collect();
    tr_args("{} is already used by {}.", &[&key, &who.join(", ")])
}

#[cfg(test)]
mod hollistic_conflict_tests {
    #[test]
    fn the_conflict_sentence_has_one_full_stop() {
        let s = super::conflict_text("Ctrl+O", &["File ▸ Open Project...".to_string()]);
        assert_eq!(s, "Ctrl+O is already used by File ▸ Open Project.");
        let s = super::conflict_text("Ctrl+K", &["Composition Settings…".to_string(), "Split Clip at Playhead".to_string()]);
        assert_eq!(s, "Ctrl+K is already used by Composition Settings, Split Clip at Playhead.");
    }
}

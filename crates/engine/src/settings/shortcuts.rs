//! Keyboard shortcut presets (Edit ▸ Keyboard Shortcuts).
//!
//! Every menu entry, registry command and frontend command, and every script File ▸ Scripts
//! lists, is *bindable*: it has a binding key
//! (the command id, plus its bound parameters for entries such as `app.settings
//! {"page":"general"}`), a scope (application-wide or a panel) and default keys. The built-in
//! preset "Hollistic Default" is After Effects' default keyboard layout and is read-only; custom
//! presets store only their differences from it. The built-in layouts "Premiere Pro style" and
//! "Filmora style" ([`layouts`]) are read-only differences of the same kind. Editing a built-in
//! preset first duplicates it (as After Effects asks you to "Save As" a custom set). The shortcut dispatcher and the menus
//! read the active preset through [`ShortcutTable`].
//!
//! Scopes, narrowest first: a *context* ([`CONTEXT_SCOPES`]: a state of the app such as editing
//! text; its shortcuts work only while it is active), a *panel* (`Project`, `Timeline`,
//! `RenderQueue`…: the panel with the keyboard) and the application. One chord can be bound once
//! per scope; the narrowest active scope runs it ([`scope_rank`]).
//!
//! Shortcut text is `Ctrl+Cmd+Alt+Shift+Key` (`Cmd` is ⌘ on macOS and Ctrl elsewhere).

use std::collections::{BTreeMap, HashMap};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Plain-language categories and explanations for the shortcut editor.
pub mod help;
/// Hollistic: the built-in Premiere Pro and Filmora style layouts.
pub mod layouts;
#[cfg(test)]
mod tests;

/// Limits on a shortcut file (the saved presets or an imported one): anything beyond them is
/// dropped, so a hostile or corrupt file can't make the table huge.
pub const MAX_PRESETS: usize = 64;
pub const MAX_OVERRIDES: usize = 5000;
pub const MAX_KEYS_PER_ACTION: usize = 8;
const MAX_KEY_TEXT: usize = 64;
const MAX_BINDING_KEY: usize = 512;
const MAX_PRESET_NAME: usize = 64;
/// Largest shortcut file `shortcuts.import` reads.
pub const MAX_IMPORT_BYTES: usize = 1 << 20;

/// A preset name made safe to show: no control characters, trimmed, at most
/// [`MAX_PRESET_NAME`] characters; `None` when nothing is left.
fn clean_name(name: &str) -> Option<String> {
    let s: String = name.chars().filter(|c| !c.is_control()).take(MAX_PRESET_NAME).collect();
    let s = s.trim();
    (!s.is_empty()).then(|| s.to_string())
}

/// Overrides cut to the limits: valid shortcut text only, a few keys per action, bounded keys.
fn clean_overrides(raw: BTreeMap<String, Vec<String>>) -> BTreeMap<String, Vec<String>> {
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        if out.len() >= MAX_OVERRIDES {
            break;
        }
        if k.is_empty() || k.len() > MAX_BINDING_KEY || k.chars().any(char::is_control) {
            continue;
        }
        let mut keys: Vec<String> = vec![];
        for s in v.iter().filter(|s| s.len() <= MAX_KEY_TEXT) {
            if let Some(n) = normalize(s)
                && !keys.contains(&n)
                && keys.len() < MAX_KEYS_PER_ACTION
            {
                keys.push(n);
            }
        }
        out.insert(k, keys);
    }
    out
}

/// How to settle a key already used by another action in the same place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OnConflict {
    /// The other action gets the key this action gives up (or loses the key when there is none).
    Swap,
    /// The other action loses the key.
    Replace,
}

/// Preset file in the config store.
pub const SHORTCUTS_FILE: &str = "shortcuts.json";
/// The built-in (read-only) preset.
pub const DEFAULT_PRESET: &str = "Hollistic Default";

/// Hollistic: `name` is a built-in, read-only preset: the default or a [`layouts`] one.
pub fn is_builtin(name: &str) -> bool {
    name == DEFAULT_PRESET || layouts::find(name).is_some()
}
/// Scope of application-wide shortcuts.
pub const APP_SCOPE: &str = "Application";

/// A frontend-only command offered for binding (tools, timeline navigation…).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UiCommand {
    pub id: String,
    pub label: String,
    pub shortcut: Option<String>,
    /// Its scope; none: from its id (`timeline.*` → Timeline, `view.*` → Composition).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// Scopes that are a state of the app rather than a panel: editing text in the viewer, a paint
/// tool active, a mask selected, a camera tool active.
pub const CONTEXT_SCOPES: &[&str] = &["TextEditing", "Paint", "Mask", "Camera"];

/// Engine commands and menu entries whose shortcuts belong to one panel or context (binding key
/// → scope). Every other one is application-wide; frontend commands state their own.
const SCOPES: &[(&str, &str)] = &[
    ("file.rememberInterpretation", "Project"),
    ("file.applyInterpretation", "Project"),
    ("project.deleteWithoutConfirmation", "Project"),
    ("renderQueue.duplicate", "RenderQueue"),
];

/// Scope of an engine command or menu entry from its binding key.
pub fn scope_of(key: &str) -> &'static str {
    SCOPES.iter().find(|(k, _)| *k == key).map_or(APP_SCOPE, |(_, s)| s)
}

pub fn is_context(scope: &str) -> bool {
    CONTEXT_SCOPES.contains(&scope)
}

/// The Timeline and the Composition panel show the same composition and share their shortcuts:
/// the layer keys work with either one focused.
pub fn panels_share(a: &str, b: &str) -> bool {
    matches!((a, b), ("Timeline", "Composition") | ("Composition", "Timeline"))
}

/// A scope as shown to people (`RenderQueue` → `Render Queue`).
pub fn scope_label(scope: &str) -> String {
    let mut out = String::with_capacity(scope.len() + 2);
    for (i, c) in scope.chars().enumerate() {
        if i > 0 && c.is_uppercase() {
            out.push(' ');
        }
        out.push(c);
    }
    out
}

/// How strongly a binding in `scope` claims a chord while the panel `focused` has the keyboard
/// and `contexts` are active: lower wins, `None` doesn't run at all. An active context, then the
/// focused panel, then the panel sharing its shortcuts, then the application. A shortcut of
/// another panel still runs when nothing nearer claims the chord (the reveal keys work from the
/// Effect Controls panel too); a context's shortcuts never run outside it. Two other panels (or
/// two active contexts) can claim a chord at the same rank: [`pick`] runs neither.
pub fn scope_rank(scope: &str, focused: &str, contexts: &[&str]) -> Option<u8> {
    if is_context(scope) {
        return contexts.contains(&scope).then_some(0);
    }
    Some(if scope == focused {
        1
    } else if panels_share(scope, focused) {
        2
    } else if scope == APP_SCOPE {
        3
    } else {
        4
    })
}

/// Which of the bindings matching one key press runs: `candidates` are (scope, physical,
/// binding), in the dispatcher's order. The narrowest scope ([`scope_rank`]) wins; at the same
/// rank an explicit physical-key binding wins, then the first one. `Err`: the best candidates
/// belong to different scopes of the same rank (two other panels, or two active contexts), so
/// none of them runs; it lists those scopes.
pub fn pick<'a, T>(candidates: impl IntoIterator<Item = (&'a str, bool, T)>, focused: &str, contexts: &[&str]) -> Result<Option<T>, Vec<String>> {
    let mut best: Option<((u8, bool), &str, T)> = None;
    let mut tied: Vec<String> = vec![];
    for (scope, physical, b) in candidates {
        let Some(rank) = scope_rank(scope, focused, contexts) else { continue };
        let at = (rank, !physical);
        match &best {
            Some((r, s, _)) if *r < at || (*r == at && *s == scope) => {}
            Some((r, _, _)) if *r == at => {
                if !tied.iter().any(|t| t == scope) {
                    tied.push(scope.to_string());
                }
            }
            _ => {
                tied = vec![scope.to_string()];
                best = Some((at, scope, b));
            }
        }
    }
    if tied.len() > 1 { Err(tied) } else { Ok(best.map(|(.., b)| b)) }
}

/// One thing a shortcut can run.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Bindable {
    /// Binding key: `command` or `command {params}`.
    pub key: String,
    pub command: String,
    #[serde(skip_serializing_if = "Value::is_null")]
    pub params: Value,
    pub label: String,
    /// Menu path (`["Layer", "New"]`) or a category for commands outside the menus.
    pub path: Vec<String>,
    /// `Application` or the panel the shortcut works in (`Timeline`, `Composition`…).
    pub scope: String,
    /// After Effects default keys.
    pub defaults: Vec<String>,
}

/// The binding key of a command with bound parameters.
pub fn binding_key(command: &str, params: &Value) -> String {
    match params {
        Value::Null => command.to_string(),
        Value::Object(m) if m.is_empty() => command.to_string(),
        p => format!("{command} {p}"),
    }
}

/// Scope of a frontend command from its id.
fn ui_scope(id: &str) -> &'static str {
    if id.starts_with("timeline.") {
        "Timeline"
    } else if id.starts_with("view.") {
        "Composition"
    } else {
        APP_SCOPE
    }
}

/// Every bindable command: menu entries, registry commands outside the menus, then the
/// frontend's own commands.
pub fn bindables(ui: &[UiCommand]) -> Vec<Bindable> {
    let mut out: Vec<Bindable> = vec![];
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut push = |b: Bindable, out: &mut Vec<Bindable>| {
        if let Some(&i) = seen.get(&b.key) {
            // Same command in two menus: merge defaults.
            for d in b.defaults {
                if !out[i].defaults.contains(&d) {
                    out[i].defaults.push(d);
                }
            }
            return;
        }
        seen.insert(b.key.clone(), out.len());
        out.push(b);
    };
    let entries = crate::menus::entries();
    for (path, e) in &entries {
        let key = binding_key(&e.command, &e.params);
        // A plain entry also gets its command's further default keys.
        let alt = if e.params.is_null() { crate::commands::find(&e.command).map_or(&[][..], |c| c.alt_shortcuts) } else { &[] };
        let defaults =
            e.shortcut.as_deref().into_iter().chain(e.alt_shortcuts.iter().map(String::as_str)).chain(alt.iter().copied()).filter_map(normalize).collect();
        push(
            Bindable {
                scope: scope_of(&key).into(),
                key,
                command: e.command.clone(),
                params: e.params.clone(),
                label: e.label.clone(),
                path: path.clone(),
                defaults,
            },
            &mut out,
        );
    }
    // File ▸ Scripts ▸ Recent Script Files lists its scripts at run time; the first one, the most
    // recent, has a key.
    let recent = json!({"recent": 0});
    push(
        Bindable {
            key: binding_key("file.runScript", &recent),
            command: "file.runScript".into(),
            params: recent,
            label: "Run Most Recent Script File".into(),
            path: vec!["File".into(), "Scripts".into(), "Recent Script Files".into()],
            scope: APP_SCOPE.into(),
            defaults: normalize("Cmd+Alt+Shift+D").into_iter().collect(),
        },
        &mut out,
    );
    for c in crate::command_specs() {
        if !c.journal || entries.iter().any(|(_, e)| e.command == c.id) {
            continue;
        }
        let defaults = c.shortcut.into_iter().chain(c.alt_shortcuts.iter().copied()).filter_map(normalize).collect();
        push(
            Bindable {
                key: c.id.to_string(),
                command: c.id.to_string(),
                params: Value::Null,
                label: c.label.to_string(),
                path: vec!["Commands".into()],
                scope: scope_of(c.id).into(),
                defaults,
            },
            &mut out,
        );
    }
    for c in ui {
        let scope = c.scope.as_deref().unwrap_or_else(|| ui_scope(&c.id));
        let cat = if scope == APP_SCOPE { "Tools & Panels".to_string() } else { scope_label(scope) };
        push(
            Bindable {
                key: c.id.clone(),
                command: c.id.clone(),
                params: Value::Null,
                label: c.label.clone(),
                path: vec![cat],
                scope: scope.into(),
                defaults: c.shortcut.as_deref().and_then(normalize).into_iter().collect(),
            },
            &mut out,
        );
    }
    // The Edit Timeline and Footage scopes' own bindables.
    out.extend(crate::shortcuts_edit::bindables());
    out
}

/// The File ▸ Scripts entries of the scripts `names` (file names, as the menu lists them), with
/// no default keys. A key is bound to the script's name, so it stays with that script when
/// scripts are added to or removed from the folder.
pub fn script_bindables(names: &[String]) -> Vec<Bindable> {
    names
        .iter()
        .map(|n| {
            let params = json!({"name": n});
            Bindable {
                key: binding_key("file.runScript", &params),
                command: "file.runScript".into(),
                params,
                label: n.clone(),
                path: vec!["File".into(), "Scripts".into()],
                scope: APP_SCOPE.into(),
                defaults: vec![],
            }
        })
        .collect()
}

/// Canonical shortcut text (`cmd+shift+k`, `Shift+Cmd+K`, `⌘⇧K` → `Cmd+Shift+K`); `None` if it
/// has no key.
pub fn normalize(s: &str) -> Option<String> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }
    let (mut ctrl, mut cmd, mut alt, mut shift) = (false, false, false, false);
    let mut key: Option<String> = None;
    let mut physical = false;
    // `Cmd++` / `+` name the plus key.
    let (head, plus) = match s.strip_suffix("++") {
        Some(h) => (h, true),
        None if s == "+" => ("", true),
        None => (s, false),
    };
    let mut parts: Vec<String> = head.split('+').filter(|p| !p.is_empty()).map(str::to_string).collect();
    // macOS glyph notation.
    if parts.len() == 1 && parts[0].chars().any(|c| "⌃⌥⇧⌘".contains(c)) {
        let p = parts.remove(0);
        let mut rest = String::new();
        for c in p.chars() {
            match c {
                '⌃' => ctrl = true,
                '⌥' => alt = true,
                '⇧' => shift = true,
                '⌘' => cmd = true,
                c => rest.push(c),
            }
        }
        if !rest.is_empty() {
            parts.push(rest);
        }
    }
    for p in parts {
        match p.to_ascii_lowercase().as_str() {
            "physical" => physical = true,
            "cmd" | "command" | "meta" | "super" | "win" => cmd = true,
            "ctrl" | "control" => ctrl = true,
            "alt" | "opt" | "option" => alt = true,
            "shift" => shift = true,
            _ => key = Some(key_name(&p)),
        }
    }
    if plus {
        key = Some("+".into());
    }
    let key = key?;
    let mut out = if physical { "Physical+".to_string() } else { String::new() };
    for (on, m) in [(ctrl, "Ctrl+"), (cmd, "Cmd+"), (alt, "Alt+"), (shift, "Shift+")] {
        if on {
            out.push_str(m);
        }
    }
    out.push_str(&key);
    Some(out)
}

fn key_name(k: &str) -> String {
    let l = k.to_ascii_lowercase();
    match l.as_str() {
        "space" | "spacebar" => "Space".into(),
        "esc" | "escape" => "Escape".into(),
        "enter" | "return" => "Enter".into(),
        "tab" => "Tab".into(),
        "backspace" => "Backspace".into(),
        "delete" | "del" => "Delete".into(),
        "home" => "Home".into(),
        "end" => "End".into(),
        "pageup" | "pgup" => "PageUp".into(),
        "pagedown" | "pgdn" => "PageDown".into(),
        "up" | "arrowup" => "ArrowUp".into(),
        "down" | "arrowdown" => "ArrowDown".into(),
        "left" | "arrowleft" => "ArrowLeft".into(),
        "right" | "arrowright" => "ArrowRight".into(),
        _ if l.starts_with("num") => format!("Num{}", &k[3..]),
        _ if l.len() > 1 && l.starts_with('f') && l[1..].chars().all(|c| c.is_ascii_digit()) => l.to_ascii_uppercase(),
        _ if k.chars().count() == 1 => k.to_uppercase(),
        _ => k.to_string(),
    }
}

/// A custom preset: differences from the default (`[]` removes a default shortcut).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    pub name: String,
    #[serde(default)]
    pub overrides: BTreeMap<String, Vec<String>>,
    /// Hollistic: the built-in layout this preset started as (a copy of Premiere Pro style…):
    /// resetting it goes back to that layout's keys.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base: Option<String>,
}

/// The saved presets and which one is active.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Keymaps {
    pub active: String,
    pub presets: Vec<Preset>,
}

impl Default for Keymaps {
    fn default() -> Self {
        Keymaps { active: DEFAULT_PRESET.into(), presets: vec![] }
    }
}

/// A conflict: another command already using the keys in an overlapping scope.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Conflict {
    pub keys: String,
    pub key: String,
    pub label: String,
    pub scope: String,
    /// The two are in different scopes, so both keep working: the narrower one runs while its
    /// panel or context is active and the other one everywhere else. `false`: the same scope,
    /// where only one of them can run.
    pub overrides: bool,
}

/// Whether shortcuts of these scopes can be active at once. Two different panels can't, except
/// the pair sharing theirs; a context can be active in any panel.
fn scopes_overlap(a: &str, b: &str) -> bool {
    // The Edit Timeline and Footage scopes overlap only themselves (S splits there
    // and reveals Scale in the Layer view).
    if crate::shortcuts_edit::is_scoped(a) || crate::shortcuts_edit::is_scoped(b) {
        return a == b;
    }
    a == b || a == APP_SCOPE || b == APP_SCOPE || panels_share(a, b) || is_context(a) || is_context(b)
}

impl Keymaps {
    pub fn from_json(text: &str) -> Keymaps {
        let mut k: Keymaps = serde_json::from_str(text).unwrap_or_default();
        k.sanitize();
        k
    }

    /// Cut a loaded file to the limits: named, distinct presets, at most [`MAX_PRESETS`], valid
    /// overrides only ([`clean_overrides`]), and an active preset that exists.
    pub fn sanitize(&mut self) {
        let mut presets: Vec<Preset> = vec![];
        for p in std::mem::take(&mut self.presets) {
            if presets.len() >= MAX_PRESETS {
                break;
            }
            let Some(name) = clean_name(&p.name) else { continue };
            if is_builtin(&name) || presets.iter().any(|q| q.name == name) {
                continue;
            }
            let base = p.base.filter(|b| layouts::find(b).is_some());
            presets.push(Preset { name, overrides: clean_overrides(p.overrides), base });
        }
        self.presets = presets;
        if !self.presets.iter().any(|p| p.name == self.active) && layouts::find(&self.active).is_none() {
            self.active = DEFAULT_PRESET.into();
        }
    }
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    /// Preset names: the default, the built-in layouts, then the custom presets.
    pub fn names(&self) -> Vec<String> {
        std::iter::once(DEFAULT_PRESET.to_string())
            .chain(layouts::all().iter().map(|p| p.name.clone()))
            .chain(self.presets.iter().map(|p| p.name.clone()))
            .collect()
    }

    /// The active custom preset (`None` while a built-in one is active).
    pub fn active_preset(&self) -> Option<&Preset> {
        self.presets.iter().find(|p| p.name == self.active)
    }

    /// Hollistic: the differences from the default of the preset named `name`: a custom
    /// preset's or a built-in layout's (none for the default itself).
    fn overrides_of(&self, name: &str) -> Option<&BTreeMap<String, Vec<String>>> {
        self.presets.iter().find(|p| p.name == name).or_else(|| layouts::find(name)).map(|p| &p.overrides)
    }

    /// Effective keys of a bindable in the active preset.
    pub fn keys_of(&self, b: &Bindable) -> Vec<String> {
        match self.overrides_of(&self.active).and_then(|o| o.get(&b.key)) {
            Some(k) => k.clone(),
            None => b.defaults.clone(),
        }
    }

    fn unique_name(&self, base: &str) -> String {
        if !self.names().iter().any(|n| n == base) {
            return base.to_string();
        }
        (2..).map(|i| format!("{base} {i}")).find(|n| !self.names().contains(n)).unwrap_or_else(|| base.to_string())
    }

    /// Make sure a custom preset is active (editing a built-in one duplicates it as "Custom").
    /// Returns the name of a preset created for the edit.
    fn ensure_custom(&mut self) -> Option<String> {
        if self.active_preset().is_some() {
            return None;
        }
        let name = self.unique_name("Custom");
        let layout = layouts::find(&self.active);
        let overrides = layout.map(|l| l.overrides.clone()).unwrap_or_default();
        self.presets.push(Preset { name: name.clone(), overrides, base: layout.map(|l| l.name.clone()) });
        self.active = name.clone();
        Some(name)
    }

    /// Set the keys of a bindable (normalized; empty = no shortcut). Returns a newly created
    /// preset name when the default was active.
    pub fn set(&mut self, b: &Bindable, keys: &[String]) -> Result<Option<String>, String> {
        let mut norm = vec![];
        for k in keys {
            let n = normalize(k).ok_or_else(|| format!("`{k}` is not a shortcut"))?;
            if !norm.contains(&n) {
                norm.push(n);
            }
        }
        let created = self.ensure_custom();
        let p = self.presets.iter_mut().find(|p| p.name == self.active).ok_or("no active preset")?;
        if norm == b.defaults {
            p.overrides.remove(&b.key);
        } else {
            p.overrides.insert(b.key.clone(), norm);
        }
        Ok(created)
    }

    /// Clear the active preset's changes (its shortcuts become the defaults).
    pub fn reset_active(&mut self) {
        let active = self.active.clone();
        let mut base = None;
        if let Some(p) = self.presets.iter_mut().find(|p| p.name == active) {
            // Hollistic: a copy of a built-in layout goes back to that layout's keys.
            base = p.base.clone().filter(|b| layouts::find(b).is_some());
            p.overrides = base.as_deref().and_then(layouts::find).map(|l| l.overrides.clone()).unwrap_or_default();
        }
        // Hollistic: the "Custom" preset a first change made for you goes with its changes, so the
        // preset menu says the default again (it still said "Custom" after Reset All). A preset
        // you named yourself stays, now matching the default.
        let auto = |n: &str| n == "Custom" || n.strip_prefix("Custom ").is_some_and(|d| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()));
        if auto(&active) {
            self.presets.retain(|p| p.name != active);
            self.active = base.unwrap_or_else(|| DEFAULT_PRESET.into());
        }
    }

    pub fn select(&mut self, name: &str) -> Result<(), String> {
        if !self.names().iter().any(|n| n == name) {
            return Err(format!("no shortcut preset `{name}`"));
        }
        self.active = name.to_string();
        Ok(())
    }

    /// Duplicate a preset (a built-in or a custom one) under a new name and activate it.
    pub fn duplicate(&mut self, from: &str, name: Option<&str>) -> Result<String, String> {
        let (overrides, base) = if from == DEFAULT_PRESET {
            (BTreeMap::new(), None)
        } else {
            let p = self.presets.iter().find(|p| p.name == from).or_else(|| layouts::find(from)).ok_or_else(|| format!("no shortcut preset `{from}`"))?;
            let base = if layouts::find(from).is_some() { Some(from.to_string()) } else { p.base.clone() };
            (p.overrides.clone(), base)
        };
        let name = self.unique_name(name.unwrap_or(&format!("{from} copy")));
        self.presets.push(Preset { name: name.clone(), overrides, base });
        self.active = name.clone();
        Ok(name)
    }

    pub fn delete(&mut self, name: &str) -> Result<(), String> {
        if is_builtin(name) {
            return Err("a built-in preset can't be deleted".into());
        }
        let n = self.presets.len();
        self.presets.retain(|p| p.name != name);
        if self.presets.len() == n {
            return Err(format!("no shortcut preset `{name}`"));
        }
        if self.active == name {
            self.active = DEFAULT_PRESET.into();
        }
        Ok(())
    }

    pub fn rename(&mut self, from: &str, to: &str) -> Result<(), String> {
        if is_builtin(from) || is_builtin(to) {
            return Err("a built-in preset can't be renamed".into());
        }
        if self.names().iter().any(|n| n == to) {
            return Err(format!("a preset named `{to}` exists"));
        }
        let p = self.presets.iter_mut().find(|p| p.name == from).ok_or_else(|| format!("no shortcut preset `{from}`"))?;
        p.name = to.to_string();
        if self.active == from {
            self.active = to.to_string();
        }
        Ok(())
    }

    /// A preset as a portable JSON document.
    pub fn export(&self, name: Option<&str>) -> Result<Value, String> {
        let name = name.unwrap_or(&self.active);
        let overrides =
            if name == DEFAULT_PRESET { BTreeMap::new() } else { self.overrides_of(name).ok_or_else(|| format!("no shortcut preset `{name}`"))?.clone() };
        Ok(json!({"format": "effectcraft-shortcuts", "version": 1, "name": name, "base": DEFAULT_PRESET, "overrides": overrides}))
    }

    /// Import an exported preset (renamed if the name is taken) and activate it.
    pub fn import(&mut self, doc: &Value, name: Option<&str>) -> Result<String, String> {
        self.import_known(doc, name, |_| true).map(|(n, _)| n)
    }

    /// [`Keymaps::import`] keeping only the actions `known` accepts (binding keys), cut to the
    /// limits. Returns the new preset's name and how many entries were dropped.
    pub fn import_known(&mut self, doc: &Value, name: Option<&str>, known: impl Fn(&str) -> bool) -> Result<(String, usize), String> {
        if !doc.is_object() {
            return Err("this is not a keyboard shortcut file".into());
        }
        if self.presets.len() >= MAX_PRESETS {
            return Err(format!("there are already {MAX_PRESETS} shortcut presets; delete one first"));
        }
        let raw = match doc.get("overrides") {
            None | Some(Value::Null) => serde_json::Map::new(),
            Some(Value::Object(m)) => m.clone(),
            Some(_) => return Err("this is not a keyboard shortcut file (no list of keys)".into()),
        };
        let total = raw.len();
        let mut wanted: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (k, v) in raw {
            if !known(&k) {
                continue;
            }
            // A single key may be written as a string; anything else is skipped.
            let keys: Vec<String> = match v {
                Value::String(s) => vec![s],
                Value::Array(a) => a.into_iter().take(MAX_KEYS_PER_ACTION * 4).filter_map(|x| x.as_str().map(str::to_string)).collect(),
                _ => continue,
            };
            wanted.insert(k, keys);
        }
        let overrides = clean_overrides(wanted);
        let dropped = total.saturating_sub(overrides.len());
        let given = name.or_else(|| doc.get("name").and_then(Value::as_str)).and_then(clean_name);
        let base = match given.as_deref() {
            Some(n) if !is_builtin(n) => n.to_string(),
            _ => "Imported".to_string(),
        };
        let name = self.unique_name(&base);
        self.presets.push(Preset { name: name.clone(), overrides, base: None });
        self.active = name.clone();
        Ok((name, dropped))
    }
}

/// Most conflicts [`ShortcutTable::all_conflicts`] lists: a preset binding every command to one
/// key would otherwise list every pair of them.
pub const MAX_CONFLICTS: usize = 10_000;

/// The active preset resolved against every bindable command.
#[derive(Clone, Debug, Default)]
pub struct ShortcutTable {
    pub bindables: Vec<Bindable>,
    /// Effective keys per binding key.
    pub keys: HashMap<String, Vec<String>>,
}

impl ShortcutTable {
    pub fn build(maps: &Keymaps, ui: &[UiCommand]) -> ShortcutTable {
        Self::build_with_scripts(maps, ui, &[])
    }

    /// [`ShortcutTable::build`] with the File ▸ Scripts entries of the scripts `scripts`, listed
    /// after the other File ▸ Scripts entries.
    pub fn build_with_scripts(maps: &Keymaps, ui: &[UiCommand], scripts: &[String]) -> ShortcutTable {
        let mut bindables = bindables(ui);
        let at = bindables.iter().rposition(|b| b.path.starts_with(&["File".to_string(), "Scripts".to_string()])).map_or(bindables.len(), |i| i + 1);
        let new: Vec<Bindable> = script_bindables(scripts).into_iter().filter(|s| !bindables.iter().any(|b| b.key == s.key)).collect();
        bindables.splice(at..at, new);
        let keys = bindables.iter().map(|b| (b.key.clone(), maps.keys_of(b))).collect();
        ShortcutTable { bindables, keys }
    }

    pub fn find(&self, key: &str) -> Option<&Bindable> {
        self.bindables.iter().find(|b| b.key == key)
    }

    /// First shortcut of a command / menu entry (for menus).
    pub fn shortcut_of(&self, command: &str, params: &Value) -> Option<&str> {
        self.keys.get(&binding_key(command, params)).and_then(|k| k.first()).map(String::as_str)
    }

    /// Every active binding: (keys, bindable).
    /// Each bindable's keys once: an imported preset can repeat a binding any number of times.
    pub fn bindings(&self) -> Vec<(&str, &Bindable)> {
        self.bindables
            .iter()
            .flat_map(|b| {
                let mut seen = std::collections::HashSet::new();
                self.keys.get(&b.key).into_iter().flatten().filter(move |k| seen.insert(k.as_str())).map(move |k| (k.as_str(), b))
            })
            .collect()
    }

    /// Other bindables using `keys` in an overlapping scope.
    pub fn conflicts(&self, b: &Bindable, keys: &str) -> Vec<Conflict> {
        let Some(keys) = normalize(keys) else { return vec![] };
        self.bindings()
            .into_iter()
            .filter(|(k, o)| *k == keys && o.key != b.key && scopes_overlap(&o.scope, &b.scope))
            .map(|(k, o)| Conflict {
                keys: k.to_string(),
                key: o.key.clone(),
                label: o.label.clone(),
                scope: o.scope.clone(),
                overrides: o.scope != b.scope && !(is_context(&o.scope) && is_context(&b.scope)),
            })
            .collect()
    }

    /// The actions that would really clash with `b` over `keys`: same place, so only one of the
    /// two could run. (A binding in another panel or context still works there; see
    /// [`Conflict::overrides`].)
    pub fn clashes(&self, b: &Bindable, keys: &str) -> Vec<Conflict> {
        self.conflicts(b, keys).into_iter().filter(|c| !c.overrides).collect()
    }

    /// What giving `b` the key `new` changes: (action, its new keys) for `b` and for each action
    /// that clashes with it ([`ShortcutTable::clashes`]), the others first. `old`: one of `b`'s
    /// keys that `new` takes the place of (none: `new` is added). `on`: how a clash is settled;
    /// `None` leaves the other actions alone (both keep the key).
    pub fn assign_plan(&self, b: &Bindable, old: Option<&str>, new: &str, on: Option<OnConflict>) -> Result<Vec<(Bindable, Vec<String>)>, String> {
        let n = normalize(new).ok_or_else(|| format!("`{new}` is not a shortcut"))?;
        let mine = self.keys.get(&b.key).cloned().unwrap_or_default();
        let old = old.and_then(normalize).filter(|o| mine.contains(o));
        let mut keys: Vec<String> = vec![];
        for k in &mine {
            let k = if Some(k) == old.as_ref() { n.clone() } else { k.clone() };
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
        if !keys.contains(&n) {
            if keys.len() >= MAX_KEYS_PER_ACTION {
                return Err(format!("an action can have at most {MAX_KEYS_PER_ACTION} keys"));
            }
            keys.push(n.clone());
        }
        let mut plan = vec![];
        if let Some(on) = on {
            for c in self.clashes(b, &n) {
                let Some(other) = self.find(&c.key) else { continue };
                let theirs = self.keys.get(&other.key).cloned().unwrap_or_default();
                let give = match (on, &old) {
                    (OnConflict::Swap, Some(o)) if *o != n && !theirs.contains(o) => Some(o.clone()),
                    _ => None,
                };
                let mut next: Vec<String> = vec![];
                for k in theirs {
                    let k = if k == n { give.clone() } else { Some(k) };
                    if let Some(k) = k
                        && !next.contains(&k)
                    {
                        next.push(k);
                    }
                }
                plan.push((other.clone(), next));
            }
        }
        plan.push((b.clone(), keys));
        Ok(plan)
    }

    /// Every pair of commands sharing keys in the same scope, or in two contexts (which can be
    /// active at once): only one of the two can run, or neither ([`pick`]). (Other pairs in
    /// different scopes are intended, see [`Conflict::overrides`].)
    /// At most [`MAX_CONFLICTS`] are listed.
    pub fn all_conflicts(&self) -> Vec<(String, Conflict)> {
        let mut by_keys: BTreeMap<&str, Vec<&Bindable>> = BTreeMap::new();
        for (k, b) in self.bindings() {
            if k != "Num*" {
                by_keys.entry(k).or_default().push(b);
            }
        }
        let mut out = vec![];
        for (k, bs) in by_keys {
            for (i, a) in bs.iter().enumerate() {
                for b in &bs[i + 1..] {
                    if out.len() >= MAX_CONFLICTS {
                        return out;
                    }
                    if a.scope == b.scope || (is_context(&a.scope) && is_context(&b.scope)) {
                        out.push((
                            a.key.clone(),
                            Conflict { keys: k.to_string(), key: b.key.clone(), label: b.label.clone(), scope: b.scope.clone(), overrides: false },
                        ));
                    }
                }
            }
        }
        out
    }
}

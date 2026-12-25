//! Interface text. Hollistic's interface is English only (captions can still be recognised and
//! translated in other languages: that is the caption tools' business, not this module's).
//!
//! The engine's menu tree, the commands and the panels all carry English labels; the functions
//! here return them unchanged. They are kept, rather than removed from every caller, so each
//! drawn label still passes through one place.

use crate::EffectcraftApp;

/// Effect names as drawn.
pub(crate) mod effects;
/// Panel, tooltip and dialog text.
pub(crate) mod ui;
use effectcraft_engine::menus::{MenuEntry, MenuNode};
pub(crate) use ui::{set_current, tr, tr_args};

/// The interface language: always English.
pub(crate) fn language(_app: &EffectcraftApp) -> &'static str {
    "en"
}

/// The web build passes the browser's languages here; the interface stays English.
pub fn set_system_locales(_requested: Option<String>, _browser: Vec<String>) {}

/// A menu row's label.
pub(crate) fn label<'a>(_app: &EffectcraftApp, _command: &str, source: &'a str) -> &'a str {
    source
}

/// A command's label drawn outside the menu bar (the dock's tab titles, the workspace bar).
pub(crate) fn command_label<'a>(_command: &str, source: &'a str) -> &'a str {
    source
}

/// A Settings page's title.
pub(crate) fn settings_page_title(title: &str) -> &str {
    title
}

/// The text a context menu draws for an item that runs `command` with `params`.
pub(crate) fn context_item(_command: &str, _params: &serde_json::Value, source: &str) -> String {
    source.to_string()
}

/// The text a menu entry draws: `shown`, which already holds computed parts (undo names, file
/// names).
pub(crate) fn entry(_app: &EffectcraftApp, _e: &MenuEntry, shown: String) -> String {
    shown
}

/// The label of a generated Effect-menu category submenu, or `None` for every other submenu.
pub(crate) fn effect_category(children: &[MenuNode], source: &str) -> Option<String> {
    (!children.is_empty() && children.iter().all(|c| matches!(c, MenuNode::Item(e) if e.command == "effect.apply"))).then(|| effects::category(source))
}

/// A submenu's label.
pub(crate) fn submenu(_app: &EffectcraftApp, _source: &str, shown: String) -> String {
    shown
}

//! Hollistic: the built-in, read-only shortcut layouts besides *Hollistic Default*: the keys
//! people know from Premiere Pro and Filmora, mapped onto Hollistic's commands where Hollistic has
//! the same action.
//!
//! A layout is a list of differences from the default, like a custom preset's overrides: an action
//! it doesn't name keeps its Hollistic key. Only the editors' well-known default keys are here
//! (split, tools, in / out, zoom, snapping, redo, export…); keys that already match (Space, J / K /
//! L, M, Delete, Shift+Delete, Ctrl+C / X / V, Ctrl+Z, Ctrl+I, Ctrl+S…) need no line. A key a
//! layout gives an action is taken from the action that had it in the same place, so a layout
//! adds no conflict (`tests.rs` checks it), and every name is a real binding key.
//!
//! Most lines are in the *Edit Timeline* scope (`shortcuts_edit`): there a key can mean one thing
//! while the timeline or viewer has the focus and keep its After Effects meaning elsewhere.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde_json::{Value, json};

use super::{Preset, binding_key, normalize};
use crate::shortcuts_edit::EDIT_SCOPE;

pub const PREMIERE: &str = "Premiere Pro style";
pub const FILMORA: &str = "Filmora style";

/// The Edit Timeline scope's binding key of `command` + `params`.
fn edit(command: &str, params: Value) -> String {
    format!("{EDIT_SCOPE}: {}", binding_key(command, &params))
}

fn tool(t: &str) -> String {
    edit("timeline.editTool", json!({"tool": t}))
}

fn preset(name: &str, rows: Vec<(String, &[&str])>) -> Preset {
    let overrides: BTreeMap<String, Vec<String>> = rows.into_iter().map(|(k, keys)| (k, keys.iter().filter_map(|s| normalize(s)).collect())).collect();
    Preset { name: name.into(), overrides, base: None }
}

fn premiere() -> Preset {
    let none = Value::Null;
    preset(
        PREMIERE,
        vec![
            // Add Edit (split at the playhead) is Ctrl+K; S is Snap.
            (edit("clip.split", none.clone()), &["Cmd+K"]),
            (edit("view.snapping", none.clone()), &["S"]),
            // N: Rolling Edit tool (C and V already match: Razor and Selection).
            (tool("roll"), &["N"]),
            // Mark In / Mark Out set the range; Shift+I / Shift+O go there.
            (edit("timeline.workAreaBegin", none.clone()), &["I"]),
            (edit("timeline.workAreaEnd", none.clone()), &["O"]),
            (edit("time.workAreaStart", none.clone()), &["Shift+I"]),
            (edit("time.workAreaEnd", none.clone()), &["Shift+O"]),
            // Zoom to sequence (= and - already zoom).
            (edit("timeline.zoomFit", none.clone()), &["\\"]),
            // Link / unlink picture and sound.
            (edit("clip.toggleLink", none.clone()), &["Cmd+L"]),
            // Speed / Duration.
            (edit("clip.speedDuration", none), &["Cmd+R"]),
        ],
    )
}

fn filmora() -> Preset {
    let none = Value::Null;
    preset(
        FILMORA,
        vec![
            // Split is Ctrl+B.
            (edit("clip.split", none.clone()), &["Cmd+B"]),
            // Snapping on / off.
            (edit("view.snapping", none.clone()), &["N"]),
            // Mark In / Mark Out.
            (edit("timeline.workAreaBegin", none.clone()), &["I"]),
            (edit("timeline.workAreaEnd", none.clone()), &["O"]),
            // Timeline zoom with Ctrl, Shift+Z fits the whole video.
            (edit("timeline.zoomIn", none.clone()), &["Cmd+="]),
            (edit("timeline.zoomOut", none.clone()), &["Cmd+-"]),
            (edit("timeline.zoomFit", none), &["Shift+Z"]),
            // Redo is Ctrl+Y (Ctrl+Shift+Z still works); Ctrl+Y made a Color Clip.
            ("edit.redo".into(), &["Cmd+Shift+Z", "Cmd+Y"]),
            ("layer.newSolid".into(), &[]),
            // Export is Ctrl+E (Ctrl+M still works); Ctrl+E was Edit Original.
            ("file.export".into(), &["Cmd+M", "Cmd+E"]),
            ("edit.editOriginal".into(), &[]),
            // Detach Audio.
            ("clip.detachAudio".into(), &["Cmd+Alt+D"]),
        ],
    )
}

static LAYOUTS: LazyLock<Vec<Preset>> = LazyLock::new(|| vec![premiere(), filmora()]);

/// The built-in layouts, in menu order (after Hollistic Default).
pub fn all() -> &'static [Preset] {
    &LAYOUTS
}

/// The built-in layout named `name`.
pub fn find(name: &str) -> Option<&'static Preset> {
    LAYOUTS.iter().find(|p| p.name == name)
}

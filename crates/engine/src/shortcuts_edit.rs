//! The shortcut scopes of the sequence Edit view ("Edit Timeline") and of the Footage
//! panel ("Footage"): real bindables with their own keys, so the shortcut editor shows them and
//! rebinding one does not move the Layer-view or global key it used to share.
//!
//! Before this, the Edit view answered to Layer-view keys rerouted at run time (`S` is Reveal Scale
//! rerouted to `clip.split`), so rebinding Split moved Reveal Scale. A [`Row`] is one bindable of
//! a scope. Its `defaults` are the keys it answers to today (`mirrors` names the commands whose
//! keys those are: a test keeps the two in step). The scopes overlap only themselves
//! ([`crate::shortcuts`]'s `scopes_overlap`), so `S` here and `S` in the Layer view is not a
//! conflict. The UI looks a pressed key up in the active scope first and falls back to the
//! global bindings (`ui-egui` `menus.rs`).

use serde_json::Value;

use crate::shortcuts::{Bindable, ShortcutTable, binding_key, normalize};

/// The Edit view's scope.
pub const EDIT_SCOPE: &str = "Edit Timeline";
/// The Footage panel's scope: `PanelKind::Footage.id()`.
pub const FOOTAGE_SCOPE: &str = "Footage";

/// One bindable of a scope.
pub struct Row {
    pub scope: &'static str,
    pub command: &'static str,
    /// The bound parameters as JSON text (`""` = none).
    pub params: &'static str,
    pub label: &'static str,
    /// The global commands whose keys `defaults` are (for the keeping-in-step test and the UI's
    /// routing: the row only runs while the Edit view / Footage panel would have rerouted one of
    /// them to `command`, see `routed`).
    pub mirrors: &'static [&'static str],
    /// `true`: the UI runs the row only when its reroute of a mirror gives `command` (the reroute
    /// holds the conditions: clips selected, focus, clipboard contents). `false`: it always runs.
    pub routed: bool,
    pub defaults: &'static [&'static str],
}

impl Row {
    pub fn params_value(&self) -> Value {
        if self.params.is_empty() { Value::Null } else { serde_json::from_str(self.params).unwrap_or(Value::Null) }
    }

    /// The row's binding key: the scope, then the command's own key (`clip.split`,
    /// `clip.nudge {"frames":1}`), so it never collides with the global bindable of the command.
    pub fn key(&self) -> String {
        format!("{}: {}", self.scope, binding_key(self.command, &self.params_value()))
    }
}

macro_rules! row {
    ($scope:expr, $cmd:expr, $params:expr, $label:expr, $mirrors:expr, $routed:expr, $defaults:expr) => {
        Row { scope: $scope, command: $cmd, params: $params, label: $label, mirrors: $mirrors, routed: $routed, defaults: $defaults }
    };
}

/// Every row of both scopes.
pub const ROWS: &[Row] = &[
    // ---- Edit Timeline: what `edit_timeline::reroute` runs for the Layer-view keys.
    row!(EDIT_SCOPE, "clip.split", "", "Split Clip at Playhead", &["timeline.reveal.scale", "edit.splitLayer"], true, &["S", "Cmd+Shift+D"]),
    row!(EDIT_SCOPE, "playback.shuttle", r#"{"direction":"reverse"}"#, "Shuttle Reverse", &["time.previousKey"], true, &["J"]),
    row!(EDIT_SCOPE, "playback.shuttle", r#"{"direction":"stop"}"#, "Shuttle Stop", &["time.nextKey"], true, &["K"]),
    row!(EDIT_SCOPE, "playback.shuttle", r#"{"direction":"forward"}"#, "Shuttle Forward", &["timeline.reveal.levels"], true, &["L"]),
    row!(
        EDIT_SCOPE,
        "clip.trimToTime",
        r#"{"edge":"in"}"#,
        "Trim Clip In to Playhead",
        &["timeline.moveInToTime", "timeline.trimInToTime"],
        true,
        &["[", "Alt+["]
    ),
    row!(
        EDIT_SCOPE,
        "clip.trimToTime",
        r#"{"edge":"out"}"#,
        "Trim Clip Out to Playhead",
        &["timeline.moveOutToTime", "timeline.trimOutToTime"],
        true,
        &["]", "Alt+]"]
    ),
    row!(EDIT_SCOPE, "time.previousEdit", "", "Go to Previous Edit Point", &["viewer.nudge.up"], true, &["ArrowUp"]),
    row!(EDIT_SCOPE, "time.nextEdit", "", "Go to Next Edit Point", &["viewer.nudge.down"], true, &["ArrowDown"]),
    row!(EDIT_SCOPE, "clip.nudge", r#"{"frames":1}"#, "Nudge Clips 1 Frame Later", &["keys.nudgeForward"], true, &["Alt+ArrowRight"]),
    row!(EDIT_SCOPE, "clip.nudge", r#"{"frames":-1}"#, "Nudge Clips 1 Frame Earlier", &["keys.nudgeBackward"], true, &["Alt+ArrowLeft"]),
    row!(EDIT_SCOPE, "clip.nudge", r#"{"frames":10}"#, "Nudge Clips 10 Frames Later", &["keys.nudgeForward10"], true, &["Alt+Shift+ArrowRight"]),
    row!(EDIT_SCOPE, "clip.nudge", r#"{"frames":-10}"#, "Nudge Clips 10 Frames Earlier", &["keys.nudgeBackward10"], true, &["Alt+Shift+ArrowLeft"]),
    row!(EDIT_SCOPE, "comp.addMarker", "", "Add Marker at Playhead", &["timeline.reveal.masks"], true, &["M"]),
    row!(EDIT_SCOPE, "time.nextMarker", "", "Go to Next Marker", &["timeline.revealAdd.masks"], true, &["Shift+M"]),
    row!(EDIT_SCOPE, "time.previousMarker", "", "Go to Previous Marker", &["layer.mask.shape"], true, &["Cmd+Shift+M"]),
    row!(EDIT_SCOPE, "clip.copy", "", "Copy Clips", &["edit.copy"], true, &["Cmd+C"]),
    row!(EDIT_SCOPE, "clip.cut", "", "Cut Clips", &["edit.cut"], true, &["Cmd+X"]),
    row!(EDIT_SCOPE, "clip.duplicate", "", "Duplicate Clips", &["edit.duplicate"], true, &["Cmd+D"]),
    row!(EDIT_SCOPE, "clip.paste", "", "Paste Clips at Playhead", &["edit.paste"], true, &["Cmd+V"]),
    row!(EDIT_SCOPE, "clip.pasteInsert", "", "Paste Insert at Playhead", &["edit.pasteReversedKeyframes"], true, &["Cmd+Shift+V"]),
    row!(EDIT_SCOPE, "clip.delete", "", "Delete Clips", &["edit.clear"], true, &["Delete"]),
    row!(EDIT_SCOPE, "clip.rippleDelete", "", "Ripple Delete", &["project.deleteWithoutConfirmation"], true, &["Shift+Delete"]),
    // The clip wording of the Layer ▸ Time / Pre-compose commands, with the keys of the ones they mirror.
    row!(EDIT_SCOPE, "clip.reverse", "", "Reverse Clip", &["layer.timeReverse"], true, &["Cmd+Alt+R"]),
    row!(EDIT_SCOPE, "clip.enableTimeRemap", "", "Enable Clip Time Remapping", &["layer.enableTimeRemap"], true, &["Cmd+Alt+T"]),
    row!(EDIT_SCOPE, "clip.precompose", "", "Group into One Clip...", &["layer.precompose"], true, &["Cmd+Shift+C"]),
    // The Edit view's tools: C and V are the Layer view's Camera and Selection tools.
    row!(EDIT_SCOPE, "timeline.editTool", r#"{"tool":"razor"}"#, "Razor Tool", &[], false, &["C"]),
    row!(EDIT_SCOPE, "timeline.editTool", r#"{"tool":"select"}"#, "Selection Tool", &[], false, &["V"]),
    // N is the global Set Work Area End, so the Rolling Edit tool has no default key (bindable).
    row!(EDIT_SCOPE, "timeline.editTool", r#"{"tool":"roll"}"#, "Rolling Edit Tool", &[], false, &[]),
    // A is the Layer view's Reveal Anchor Point.
    row!(EDIT_SCOPE, "timeline.editTool", r#"{"tool":"trackForward"}"#, "Track Select Forward Tool", &[], false, &["A"]),
    // U (upstream's Reveal Properties with Keyframes) links / unlinks picture and sound here.
    row!(EDIT_SCOPE, "clip.toggleLink", "", "Link / Unlink Audio and Video", &[], false, &["U"]),
    // F (the Layer view's Reveal Mask Feather).
    row!(EDIT_SCOPE, "clip.matchFrame", "", "Match Frame", &["timeline.reveal.feather"], true, &["F"]),
    // Hollistic: no default keys; the Premiere Pro and Filmora layouts (`shortcuts::layouts`) bind them.
    row!(EDIT_SCOPE, "view.snapping", "", "Snapping On / Off", &[], false, &[]),
    row!(EDIT_SCOPE, "timeline.workAreaBegin", "", "Mark In (Set Range Start)", &[], false, &[]),
    row!(EDIT_SCOPE, "timeline.workAreaEnd", "", "Mark Out (Set Range End)", &[], false, &[]),
    row!(EDIT_SCOPE, "time.workAreaStart", "", "Go to Range Start", &[], false, &[]),
    row!(EDIT_SCOPE, "time.workAreaEnd", "", "Go to Range End", &[], false, &[]),
    row!(EDIT_SCOPE, "timeline.zoomIn", "", "Zoom In on the Timeline", &[], false, &[]),
    row!(EDIT_SCOPE, "timeline.zoomOut", "", "Zoom Out on the Timeline", &[], false, &[]),
    row!(EDIT_SCOPE, "timeline.zoomFit", "", "Zoom to Fit the Timeline", &[], false, &[]),
    row!(EDIT_SCOPE, "clip.speedDuration", "", "Speed / Duration...", &[], false, &[]),
    // ---- Footage: the trim window's keys (`trim_window::keys`).
    row!(FOOTAGE_SCOPE, "footage.setIn", "", "Set In Point", &["time.layerIn"], true, &["I"]),
    row!(FOOTAGE_SCOPE, "footage.setOut", "", "Set Out Point", &["time.layerOut"], true, &["O"]),
    row!(FOOTAGE_SCOPE, "footage.clearInOut", "", "Clear In and Out", &["footage.panelClearInOut"], true, &["Alt+X"]),
    row!(FOOTAGE_SCOPE, "footage.go", r#"{"to":"in"}"#, "Go to In Point", &["footage.panelGoToIn", "time.workAreaStart"], true, &["Shift+I", "Shift+Home"]),
    row!(FOOTAGE_SCOPE, "footage.go", r#"{"to":"out"}"#, "Go to Out Point", &["footage.panelGoToOut", "time.workAreaEnd"], true, &["Shift+O", "Shift+End"]),
    row!(FOOTAGE_SCOPE, "footage.go", r#"{"to":"start"}"#, "Go to Start", &["time.start"], true, &["Home", "Cmd+Alt+ArrowLeft"]),
    row!(FOOTAGE_SCOPE, "footage.go", r#"{"to":"end"}"#, "Go to End", &["time.end"], true, &["End", "Cmd+Alt+ArrowRight"]),
    row!(FOOTAGE_SCOPE, "footage.step", r#"{"frames":1}"#, "Next Frame", &["time.arrow.next", "time.nextFrame"], true, &["ArrowRight", "PageDown"]),
    row!(FOOTAGE_SCOPE, "footage.step", r#"{"frames":-1}"#, "Previous Frame", &["time.arrow.previous", "time.previousFrame"], true, &["ArrowLeft", "PageUp"]),
    row!(
        FOOTAGE_SCOPE,
        "footage.step",
        r#"{"frames":10}"#,
        "Forward 10 Frames",
        &["time.arrow.forward10", "time.forward10"],
        true,
        &["Shift+ArrowRight", "Shift+PageDown"]
    ),
    row!(
        FOOTAGE_SCOPE,
        "footage.step",
        r#"{"frames":-10}"#,
        "Back 10 Frames",
        &["time.arrow.back10", "time.back10"],
        true,
        &["Shift+ArrowLeft", "Shift+PageUp"]
    ),
    row!(FOOTAGE_SCOPE, "footage.panelShuttle", r#"{"direction":"reverse"}"#, "Shuttle Reverse", &["time.previousKey"], true, &["J"]),
    row!(FOOTAGE_SCOPE, "footage.panelShuttle", r#"{"direction":"stop"}"#, "Shuttle Stop", &["time.nextKey"], true, &["K"]),
    row!(FOOTAGE_SCOPE, "footage.panelShuttle", r#"{"direction":"forward"}"#, "Shuttle Forward", &["timeline.reveal.levels"], true, &["L"]),
    row!(FOOTAGE_SCOPE, "footage.panelPlay", "", "Play / Pause", &["playback.toggle"], true, &["Space"]),
    // M logs a marker on the footage (the numpad * too, through `trim_window`).
    row!(FOOTAGE_SCOPE, "footage.addMarker", "", "Add Footage Marker", &["timeline.reveal.masks"], true, &["M"]),
    // Edit view Insert (,) and Overwrite (.) from the trim window.
    row!(FOOTAGE_SCOPE, "footage.rippleInsertEdit", "", "Insert", &["view.zoomOut"], true, &[","]),
    row!(FOOTAGE_SCOPE, "footage.overlayEdit", "", "Overwrite", &["view.zoomIn"], true, &["."]),
];

/// The rows as bindables, appended by `shortcuts::bindables` (one line there).
pub fn bindables() -> Vec<Bindable> {
    ROWS.iter()
        .map(|r| Bindable {
            key: r.key(),
            command: r.command.to_string(),
            params: r.params_value(),
            label: r.label.to_string(),
            path: vec![r.scope.to_string()],
            scope: r.scope.to_string(),
            defaults: r.defaults.iter().filter_map(|d| normalize(d)).collect(),
        })
        .collect()
}

/// Whether `scope` is one of the two scopes of this file (they overlap only themselves).
pub fn is_scoped(scope: &str) -> bool {
    scope == EDIT_SCOPE || scope == FOOTAGE_SCOPE
}

/// The row behind a bindable's key.
pub fn row_of(key: &str) -> Option<&'static Row> {
    ROWS.iter().find(|r| r.key() == key)
}

/// The active preset's bindings of `scope`: (keys, bindable).
pub fn bindings_in<'a>(table: &'a ShortcutTable, scope: &str) -> Vec<(&'a str, &'a Bindable)> {
    table.bindings().into_iter().filter(|(_, b)| b.scope == scope).collect()
}

/// The first key of `command` (+ `params`) in `scope`, as set in the active preset.
pub fn shortcut_in<'a>(table: &'a ShortcutTable, scope: &str, command: &str, params: &Value) -> Option<&'a str> {
    let key = format!("{scope}: {}", binding_key(command, params));
    table.keys.get(&key).and_then(|k| k.first()).map(String::as_str)
}

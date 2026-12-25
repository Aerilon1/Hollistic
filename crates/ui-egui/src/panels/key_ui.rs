//! The keyframe pieces the layer timeline (`timeline.rs`) and the Edit
//! timeline's keyframe lane (`edit_timeline/key_lane.rs`) share: how a key looks (its glyph shows
//! the in / out interpolation: linear, ease, hold; a roving key is a dot), what a click on it
//! selects, its right-click menu, what a double-click opens and how far a key drag moves.
//! Moved out of `timeline.rs` without a change in behaviour (a head start on phase D's
//! `timeline_core`).

use effectcraft_engine::keyframe::{Interp, Keyframe, Value};
use effectcraft_engine::project::{Layer, Property};
use egui::{Color32, Pos2, Rect, Stroke, StrokeKind, Vec2, vec2};
use serde_json::json;

use crate::icons;
use crate::theme::Tokens;
use crate::{EffectcraftApp, widgets};

/// The size of a keyframe glyph and the radius of a roving key's dot.
pub(crate) const KEY_GLYPH_SIZE: f32 = 11.0;
pub(crate) const ROVING_KEY_RADIUS: f32 = 2.5;

/// The rect a key's marker covers on screen (its hit rect is larger).
pub(crate) fn key_glyph_rect(k: &Keyframe, center: Pos2) -> Rect {
    if k.roving {
        Rect::from_center_size(center, Vec2::splat(ROVING_KEY_RADIUS * 2.0))
    } else {
        let icon = k.icon();
        icons::keyframe_bounds(center, KEY_GLYPH_SIZE, icon.left, icon.right)
    }
}

/// A key's colour: its label's (brighter when selected), else the theme's keyframe colours;
/// muted keys are faint (they stay visible and editable but no longer drive the value).
pub(crate) fn key_color(t: &Tokens, k: &Keyframe, selected: bool) -> Color32 {
    let kcol = match effectcraft_engine::color::Label::ALL.get(k.label as usize).filter(|_| k.label > 0) {
        Some(l) => {
            let c = t.label(*l);
            if selected { c } else { c.gamma_multiply(0.75) }
        }
        None if selected => t.keyframe_selected,
        None => t.keyframe,
    };
    if k.muted { kcol.gamma_multiply(0.35) } else { kcol }
}

/// Paints one keyframe marker centred on `c` in colour `kcol` (its halves show the in / out
/// interpolation; the Edit timeline's lane dims keys outside the clip); returns its hit rect.
pub(crate) fn paint_key_tinted(p: &egui::Painter, k: &Keyframe, c: Pos2, kcol: Color32) -> Rect {
    let icon = k.icon();
    if k.roving {
        // Roving keys: a small dot (their time follows their neighbours).
        p.circle_filled(c, ROVING_KEY_RADIUS, kcol);
    } else {
        icons::keyframe(p, c, KEY_GLYPH_SIZE, icon.left, icon.right, kcol);
    }
    Rect::from_center_size(c, vec2(12.0, 14.0))
}

/// The commands a click (or the start of a drag) on a key sends. `this_key` is the
/// `keys.select` parameters naming the key. Shift+click puts it in or out of the selection.
/// In the layer timeline (`ctrl_toggles` false) Ctrl+click switches it between Linear and Auto
/// Bezier and Ctrl+Alt+click turns Hold on or off, as After Effects does; the Edit timeline's lane
/// (`ctrl_toggles`) follows the Edit timeline's clips instead: Ctrl+click is like Shift+click.
pub(crate) fn click_actions(
    k: &Keyframe,
    selected: bool,
    mods: egui::Modifiers,
    clicked: bool,
    drag_started: bool,
    this_key: &serde_json::Value,
    ctrl_toggles: bool,
) -> Vec<(String, serde_json::Value)> {
    let mut actions = vec![];
    if clicked && mods.command && !ctrl_toggles {
        // Ctrl+click: Linear ↔ Auto Bezier; Ctrl+Alt+click: Hold on / off.
        actions.push(("keys.select".into(), this_key.clone()));
        if mods.alt {
            actions.push(("keys.toggleHold".into(), json!({})));
        } else {
            let linear = k.in_interp == Interp::Linear && k.out_interp == Interp::Linear;
            actions.push(("keys.interpolation".into(), json!({"interpolation": if linear { "autoBezier" } else { "linear" }})));
        }
    } else if clicked && (mods.shift || (ctrl_toggles && mods.command)) {
        // Shift+click: in or out of the selection.
        let mut p = this_key.clone();
        p["toggle"] = json!(true);
        actions.push(("keys.select".into(), p));
    } else if (clicked || drag_started) && !selected {
        let mut p = this_key.clone();
        p["add"] = json!(mods.shift || (ctrl_toggles && mods.command));
        actions.push(("keys.select".into(), p));
    }
    actions
}

/// What a double-click on a key does: edit its value (numeric properties, the Edit Value
/// dialog, as After Effects does), else `None` (the caller puts the playhead on the key).
pub(crate) fn double_click_action(layer: &Layer, prop: &Property, k: &Keyframe) -> Option<(String, serde_json::Value)> {
    matches!(k.value, Value::Scalar(_) | Value::Vec2(_) | Value::Vec3(_))
        .then(|| ("keys.set".to_string(), json!({"layer": layer.id.0, "prop": prop.uid, "time": k.time.seconds()})))
}

/// How many frames a key drag has moved the keys: from the grabbed key's comp time `anchor`
/// (seconds), with the button pressed at `origin_x` and the pointer at `x` now, onto the nearest
/// of `snap` within 8 points when there are candidates.
pub(crate) fn drag_frames(anchor: f64, origin_x: f32, x: f32, pps: f64, fd: f64, snap: Option<&[f64]>) -> i64 {
    let mut target = anchor + (x - origin_x) as f64 / pps;
    if let Some(cands) = snap {
        target = super::timeline_core::snap_time(cands, target, 8.0 / pps);
    }
    let frames = (target - anchor) / fd;
    if frames.is_finite() { frames.round().clamp(-1e9, 1e9) as i64 } else { 0 }
}

/// Paints a selection box (the marquee) as the layer timeline does.
pub(crate) fn paint_marquee(p: &egui::Painter, t: &Tokens, r: Rect) {
    p.rect_filled(r, 0.0, t.accent.gamma_multiply(0.12));
    p.rect_stroke(r, 0.0, Stroke::new(1.0, t.accent), StrokeKind::Inside);
}

/// The commands of a keyframe's right-click menu. They act on the selected keys, so a menu opened
/// on an unselected key selects it first. A locked layer's keys can still be copied and selected,
/// but not edited. Select All Keyframes runs `keys.selectAll` with `select_all` (the keyframe lane
/// names the properties it shows).
#[allow(clippy::too_many_arguments)]
pub(crate) fn key_menu_with(
    ui: &mut egui::Ui,
    app: &EffectcraftApp,
    layer: &Layer,
    prop: &Property,
    k: &Keyframe,
    selected: bool,
    select_all: &serde_json::Value,
    actions: &mut Vec<(String, serde_json::Value)>,
) {
    let t = app.tokens;
    let locked = layer.switches.locked;
    let uid = &prop.uid;
    let this_key = json!({"layer": layer.id.0, "prop": uid, "time": k.time.seconds()});
    for (lbl, cmd, params) in [
        ("Edit Value…", "keys.set", this_key.clone()),
        ("-", "", json!({})),
        ("Copy", "keys.copy", json!({})),
        ("Paste", "keys.paste", json!({})),
        ("-", "", json!({})),
        ("Select Equal Keyframes", "keys.selectEqual", json!({})),
        ("Select Previous Keyframes", "keys.selectPrevious", json!({})),
        ("Select Following Keyframes", "keys.selectFollowing", json!({})),
        ("-", "", json!({})),
        ("Keyframe Interpolation…", "keys.interpolation", json!({})),
        ("Keyframe Velocity…", "keys.velocity", json!({})),
        ("Toggle Hold Keyframe", "keys.toggleHold", json!({})),
        (if k.muted { "Unmute Keyframes" } else { "Mute Keyframes" }, "keys.setMuted", json!({"muted": !k.muted})),
        ("Rove Across Time", "keys.interpolation", json!({"roving": !k.roving})),
        ("-", "", json!({})),
        ("Easy Ease", "keys.easyEase", json!({})),
        ("Easy Ease In", "keys.easyEaseIn", json!({})),
        ("Easy Ease Out", "keys.easyEaseOut", json!({})),
        ("Time-Reverse Keyframes", "keys.timeReverse", json!({})),
        ("-", "", json!({})),
        ("Linear", "keys.interpolation", json!({"interpolation": "linear"})),
        ("Bezier", "keys.interpolation", json!({"interpolation": "bezier"})),
        ("Auto Bezier", "keys.interpolation", json!({"interpolation": "autoBezier"})),
        ("Select All Keyframes", "keys.selectAll", select_all.clone()),
        ("Delete", "keys.delete", json!({})),
    ] {
        if lbl == "Time-Reverse Keyframes" {
            curve_menus(ui, locked, selected, &this_key, actions);
        }
        if lbl == "Select All Keyframes" {
            // Keyframe colour labels.
            ui.add_enabled_ui(!locked, |ui| {
                ui.menu_button(crate::i18n::tr("Label"), |ui| {
                    for (i, l) in effectcraft_engine::color::Label::ALL.into_iter().enumerate() {
                        if widgets::label_entry(ui, l, &app.session.prefs.label_name(l), k.label as usize == i, &t).clicked() {
                            if !selected {
                                actions.push(("keys.select".into(), json!({"keys": [this_key.clone()]})));
                            }
                            actions.push(("keys.setLabel".into(), json!({"label": i})));
                            ui.close();
                        }
                    }
                });
            });
        }
        if lbl == "-" {
            ui.separator();
            continue;
        }
        if lbl == "Rove Across Time" && !prop.spatial {
            continue;
        }
        if lbl == "Edit Value…" && !matches!(k.value, Value::Scalar(_) | Value::Vec2(_) | Value::Vec3(_)) {
            continue;
        }
        let edits = !matches!(cmd, "keys.copy" | "keys.selectEqual" | "keys.selectPrevious" | "keys.selectFollowing" | "keys.selectAll");
        // An unselected key is selected before the command runs, and locked keys cannot be selected.
        let unselectable = locked && !selected && cmd != "keys.selectAll";
        if ui.add_enabled(!(unselectable || locked && edits), egui::Button::new(crate::i18n::context_item(cmd, &params, lbl))).clicked() {
            if !selected {
                actions.push(("keys.select".into(), json!({"keys": [this_key.clone()]})));
            }
            actions.push((cmd.into(), params));
            ui.close();
        }
    }
}

/// Hollistic: the transition curve submenus of a key's menu (`keys.curve`): Curve After
/// Keyframe, Curve Before Keyframe and Curve on Both Sides, each with every preset. An unselected
/// key is selected first, as for the menu's other rows.
pub(crate) fn curve_menus(ui: &mut egui::Ui, locked: bool, selected: bool, this_key: &serde_json::Value, actions: &mut Vec<(String, serde_json::Value)>) {
    use effectcraft_engine::keyframe::presets::{Curve, Side};
    for (title, side) in [("Curve After Keyframe", Side::After), ("Curve Before Keyframe", Side::Before), ("Curve on Both Sides", Side::Both)] {
        ui.add_enabled_ui(!locked, |ui| {
            ui.menu_button(crate::i18n::tr(title), |ui| {
                for c in Curve::ALL {
                    if ui.button(crate::i18n::tr(c.label())).clicked() {
                        if !selected {
                            actions.push(("keys.select".into(), json!({"keys": [this_key.clone()]})));
                        }
                        actions.push(("keys.curve".into(), json!({"curve": c.id(), "side": side.id()})));
                        ui.close();
                    }
                }
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The drag step snaps onto a candidate within 8 points and rounds to whole frames.
    #[test]
    fn drag_frames_rounds_and_snaps() {
        // 100 px per second, 30 fps: 50 px is 0.5 s = 15 frames.
        assert_eq!(drag_frames(1.0, 0.0, 50.0, 100.0, 1.0 / 30.0, None), 15);
        // A candidate 4 px away wins.
        assert_eq!(drag_frames(1.0, 0.0, 46.0, 100.0, 1.0 / 30.0, Some(&[1.5])), 15);
        // One 20 px away does not.
        assert_eq!(drag_frames(1.0, 0.0, 30.0, 100.0, 1.0 / 30.0, Some(&[1.5])), 9);
        // A degenerate frame length moves nothing.
        assert_eq!(drag_frames(1.0, 0.0, 30.0, 100.0, 0.0, None), 0);
    }

    /// The lane's Ctrl+click adds to the selection; the layer timeline's switches the interpolation.
    #[test]
    fn ctrl_click_toggles_in_the_lane_and_changes_interpolation_in_the_layer_timeline() {
        let k = Keyframe::new(effectcraft_engine::time::Tick::ZERO, Value::Scalar(1.0));
        let key = json!({"keys": [{"layer": 1, "prop": 2, "time": 0.0}]});
        let ctrl = egui::Modifiers::COMMAND;
        let lane = click_actions(&k, false, ctrl, true, false, &key, true);
        assert_eq!(lane.len(), 1);
        assert_eq!(lane[0].0, "keys.select");
        assert_eq!(lane[0].1["toggle"], json!(true));
        let layer = click_actions(&k, false, ctrl, true, false, &key, false);
        assert_eq!(layer.iter().map(|a| a.0.as_str()).collect::<Vec<_>>(), ["keys.select", "keys.interpolation"]);
        // A plain click on a selected key changes nothing (a drag may follow).
        assert!(click_actions(&k, true, egui::Modifiers::NONE, true, false, &key, true).is_empty());
    }
}

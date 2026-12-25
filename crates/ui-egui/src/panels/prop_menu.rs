//! Hollistic: a property's right-click menu and its expression row in the
//! inspector (Effect Controls' rows, including the masks, animators, shapes and camera options
//! above the effects, and the Properties page's rows), so the Edit view edits expressions without
//! the layer timeline.
//!
//! The menu: Edit Value…, Reset, Separate Dimensions (Position), Add / Edit / Remove Expression,
//! Enable / Disable Expression, Convert Expression to Keyframes and, on an animated property, a
//! Keyframes submenu (Linear, Smooth, Hold, Easy Ease, Keyframe Interpolation…) for all its keys.
//! Ported from the layer timeline's `prop_menu`.
//!
//! The expression row sits under a property that has an expression: "=" turns it on or off, the
//! pick whip links it to another property ([`super::inspector_whip`]), ⓕ inserts from the
//! Expression Language menu, ⚠ shows a syntax error, and the editor ([`super::expr_editor`])
//! commits on leaving it or Ctrl+Enter. Ported from the layer timeline's expression rows.
//!
//! Automation ids, from the row's base (`effectControls.prop.<uid>`, `properties.prop.<uid>`):
//! `<base>.menu.<item>` (`editValue`, `reset`, `separateDimensions`, `addExpression`,
//! `editExpression`, `toggleExpression`, `removeExpression`, `convertExpression`, `keys`,
//! `keys.<kind>`) and `<base>.expression`, `.exprEnable`, `.pickWhip`, `.exprLanguage`,
//! `.exprError`.

use effectcraft_engine::keyframe::Value;
use effectcraft_engine::project::{Layer, Property};
use egui::{Align2, Color32, Rect, Sense, Stroke, StrokeKind, pos2, vec2};
use serde_json::json;

use crate::EffectcraftApp;
use crate::automation::Registry;
use crate::i18n::tr;
use crate::theme::Tokens;

pub(crate) type Actions = Vec<(String, serde_json::Value)>;

/// The height of one line of an expression row.
pub(crate) const LINE: f32 = 18.0;
/// An expression row grows with its text up to this many lines.
const MAX_LINES: usize = 8;

/// The expression editor's id for the row `base`.
fn edit_id(base: &str) -> egui::Id {
    egui::Id::unique(("insp-expr-edit", base))
}

/// The text being typed in the row `base` (while its editor has the keyboard).
fn buf_id(base: &str) -> egui::Id {
    egui::Id::unique(("insp-expr-buf", base))
}

/// An expression editor that takes the keyboard when it is next drawn, with its whole text
/// selected (after Add / Edit Expression), and the pass it was asked for in.
#[derive(Clone, Copy, Debug)]
struct Focus {
    edit: egui::Id,
    pass: u64,
}

fn focus_id() -> egui::Id {
    egui::Id::unique("insp-expr-focus")
}

fn focus_expression(ctx: &egui::Context, base: &str) {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(focus_id(), Focus { edit: edit_id(base), pass }));
}

/// Is property `uid` the layer's Position (or, separated, its X, Y or Z Position)?
fn is_position(layer: &Layer, uid: u64) -> bool {
    layer.transform().is_some_and(|tr| ["position", "positionX", "positionY", "positionZ"].iter().any(|m| tr.get(m).is_some_and(|p| p.uid == uid)))
}

/// The keyframe kinds the Keyframes submenu sets on all of a property's keys: (key, label, command,
/// parameters).
const KEY_KINDS: [(&str, &str, &str, &str); 5] = [
    ("linear", "Linear", "keys.interpolation", "linear"),
    ("smooth", "Smooth", "keys.interpolation", "autoBezier"),
    ("hold", "Hold", "keys.interpolation", "hold"),
    ("easyEase", "Easy Ease", "keys.easyEase", ""),
    ("more", "Keyframe Interpolation…", "keys.interpolation", ""),
];

/// The property's right-click menu. `base` is the row's automation id (`effectControls.prop.<uid>`).
pub(crate) fn menu(ui: &mut egui::Ui, auto: &mut Registry, base: &str, layer: &Layer, prop: &Property, actions: &mut Actions) {
    let (l, uid) = (layer.id.0, prop.uid);
    let ctx = ui.ctx().clone();
    let mut item = |ui: &mut egui::Ui, key: &str, label: &str, selected: bool, act: Option<(&str, serde_json::Value)>| -> bool {
        let text = match &act {
            Some((cmd, params)) => crate::i18n::context_item(cmd, params, label),
            None => tr(label).to_string(),
        };
        let resp = ui.add(egui::Button::new(text).selected(selected));
        auto.add(&format!("{base}.menu.{key}"), resp.rect, label);
        let clicked = resp.clicked();
        if clicked {
            if let Some((cmd, params)) = act {
                actions.push((cmd.into(), params));
            }
            ui.close();
        }
        clicked
    };
    if matches!(prop.value, Value::Scalar(_) | Value::Vec2(_) | Value::Vec3(_)) {
        item(ui, "editValue", "Edit Value…", false, Some(("prop.set", json!({"layer": l, "prop": uid}))));
    }
    item(ui, "reset", "Reset", false, Some(("prop.reset", json!({"layer": l, "prop": uid}))));
    if is_position(layer, uid) {
        let separated = layer.transform().is_some_and(|tr| tr.get("positionX").is_some());
        item(ui, "separateDimensions", "Separate Dimensions", separated, Some(("prop.separateDimensions", json!({"layer": l, "value": !separated}))));
    }
    if prop.static_only {
        return;
    }
    ui.separator();
    match &prop.expr {
        None => {
            if item(ui, "addExpression", "Add Expression", false, Some(("prop.setExpression", json!({"layer": l, "prop": uid, "enabled": true})))) {
                focus_expression(&ctx, base);
            }
        }
        Some(e) => {
            if item(ui, "editExpression", "Edit Expression", false, None) {
                focus_expression(&ctx, base);
            }
            let label = if e.enabled { "Disable Expression" } else { "Enable Expression" };
            item(ui, "toggleExpression", label, false, Some(("prop.setExpression", json!({"layer": l, "prop": uid, "enabled": !e.enabled}))));
            item(ui, "removeExpression", "Remove Expression", false, Some(("prop.setExpression", json!({"layer": l, "prop": uid, "expression": ""}))));
            item(
                ui,
                "convertExpression",
                "Convert Expression to Keyframes",
                false,
                Some(("prop.convertExpressionToKeyframes", json!({"layer": l, "prop": uid}))),
            );
        }
    }
    if prop.is_animated() {
        ui.separator();
        let r = ui.menu_button(tr("Keyframes"), |ui| {
            for (key, label, cmd, kind) in KEY_KINDS {
                let resp = ui.button(tr(label));
                auto.add(&format!("{base}.menu.keys.{key}"), resp.rect, label);
                if resp.clicked() {
                    // Every key of the property, then the change (or the dialog, for "…").
                    actions.push(("prop.select".into(), json!({"layer": l, "prop": uid, "selectKeys": true})));
                    actions.push((cmd.into(), if kind.is_empty() { json!({}) } else { json!({"interpolation": kind}) }));
                    ui.close();
                }
            }
        });
        auto.add(&format!("{base}.menu.keys"), r.response.rect, "Keyframes");
    }
}

/// How many lines the expression row of `prop` (row `base`) takes: 0 without an expression,
/// else its text's (the text being typed, so it grows), up to [`MAX_LINES`].
pub(crate) fn expr_lines(ctx: &egui::Context, base: &str, prop: &Property) -> usize {
    let Some(e) = prop.expr.as_ref() else { return 0 };
    let typed = ctx.data(|d| d.get_temp::<String>(buf_id(base)));
    typed.as_deref().unwrap_or(&e.text).split('\n').count().clamp(1, MAX_LINES)
}

/// The height [`expr_row`] takes for `prop`.
pub(crate) fn expr_height(ctx: &egui::Context, base: &str, prop: &Property) -> f32 {
    match expr_lines(ctx, base, prop) {
        0 => 0.0,
        n => n as f32 * LINE + 6.0,
    }
}

/// The expression row of `prop` at `r` (its controls from `x0`); edits go on `actions`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expr_row(
    app: &mut EffectcraftApp,
    ui: &mut egui::Ui,
    p: &egui::Painter,
    base: &str,
    layer: &Layer,
    prop: &Property,
    r: Rect,
    x0: f32,
    actions: &mut Actions,
) {
    let Some(ex) = prop.expr.as_ref() else { return };
    let t = app.tokens;
    let ctx = ui.ctx().clone();
    let (lid, uid) = (layer.id.0, prop.uid);
    let (edit, buf_key) = (edit_id(base), buf_id(base));
    p.rect_filled(r, 0.0, t.expr_bg);
    let cy = r.min.y + LINE / 2.0 + 3.0;
    // "=": the expression on or off.
    let en_r = Rect::from_center_size(pos2(x0 + 8.0, cy), vec2(16.0, 16.0));
    let en = ui.interact(en_r, egui::Id::unique(("insp-expr-en", base)), Sense::click()).on_hover_text(tr("Turn the expression on or off"));
    p.rect_stroke(en_r.shrink(1.0), 2.0, Stroke::new(1.0, t.separator), StrokeKind::Inside);
    p.text(en_r.center(), Align2::CENTER_CENTER, if ex.enabled { "=" } else { "≠" }, Tokens::semibold(13.0), if ex.enabled { t.expr_text } else { t.text_dim });
    en.widget_info(|| egui::WidgetInfo::selected(egui::Role::CheckBox, true, ex.enabled, "Enable Expression"));
    app.auto.add(&format!("{base}.exprEnable"), en_r, "Enable Expression");
    if en.clicked() {
        actions.push(("prop.setExpression".into(), json!({"layer": lid, "prop": uid, "enabled": !ex.enabled})));
    }
    // The pick whip: dropped on a property, the expression becomes a reference to it.
    let whip_r = Rect::from_center_size(pos2(x0 + 28.0, cy), vec2(15.0, 15.0));
    let whip = super::inspector_whip::button(
        ui,
        &mut app.auto,
        &t,
        p,
        whip_r,
        (super::inspector_whip::EXPR, lid, uid),
        &[lid],
        super::inspector_whip::WhipText {
            auto: &format!("{base}.pickWhip"),
            label: "Expression pick whip",
            hint: tr("Pick whip: drag onto a property to link to it"),
        },
    );
    if whip.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_pressed()) {
        // Pressed while the expression is being typed: the reference goes in at the cursor.
        let into = ctx.data(|d| d.get_temp::<String>(buf_key)).map(|buf| {
            let n = buf.chars().count();
            let sel = egui::text_edit::TextEditState::load(&ctx, edit)
                .and_then(|st| st.cursor.char_range())
                .map_or([n, n], |c| [c.primary.index.0.min(c.secondary.index.0).min(n), c.primary.index.0.max(c.secondary.index.0).min(n)]);
            (buf, sel)
        });
        let key = super::inspector_whip::into_id(uid);
        ctx.data_mut(|d| {
            if let Some(into) = into {
                d.insert_temp(key, into);
            } else {
                d.remove::<super::inspector_whip::WhipInto>(key);
            }
        });
    }
    // ⓕ: the Expression Language menu inserts at the cursor.
    let lang_r = Rect::from_center_size(pos2(x0 + 48.0, cy), vec2(16.0, 16.0));
    let lang = ui.interact(lang_r, egui::Id::unique(("insp-expr-lang", base)), Sense::click()).on_hover_text(tr("Expression Language Menu"));
    p.circle_stroke(lang_r.center(), 6.5, Stroke::new(1.0, if lang.hovered() { t.text } else { t.text_dim }));
    p.text(lang_r.center(), Align2::CENTER_CENTER, "f", Tokens::semibold(10.0), if lang.hovered() { t.text } else { t.text_dim });
    app.auto.add(&format!("{base}.exprLanguage"), lang_r, "Expression Language Menu");
    let mut picked: Option<&'static str> = None;
    egui::Popup::menu(&lang).style(crate::widgets::menu_style).show(|ui| {
        for (cat, items) in effectcraft_engine::commands::expr_tools::language_menu() {
            ui.menu_button(cat, |ui| {
                crate::widgets::menu_scroll(ui, false, |ui| {
                    for (label, text) in items {
                        if ui.button(label).clicked() {
                            picked = Some(text);
                            ui.close();
                        }
                    }
                })
            });
        }
    });
    if let Some(text) = picked {
        let cur: String = ctx.data(|d| d.get_temp(buf_key)).unwrap_or_else(|| ex.text.clone());
        let n = cur.chars().count();
        let at = egui::text_edit::TextEditState::load(&ctx, edit).and_then(|st| st.cursor.char_range()).map_or(n, |c| c.primary.index.0).min(n);
        let byte = cur.char_indices().nth(at).map_or(cur.len(), |(b, _)| b);
        let mut next = cur.clone();
        next.insert_str(byte, text);
        actions.push(("prop.setExpression".into(), json!({"layer": lid, "prop": uid, "expression": next})));
        ctx.data_mut(|d| d.remove::<String>(buf_key));
    }
    // ⚠: a syntax error (the expression is off until it is fixed).
    if let Some(check) = app.session.expr_check
        && let Err(e) = check(&ex.text)
    {
        let wr = Rect::from_center_size(pos2(x0 + 66.0, cy), vec2(14.0, 14.0));
        p.text(wr.center(), Align2::CENTER_CENTER, "⚠", Tokens::ui(12.0), Color32::from_rgb(0xf0, 0xa0, 0x30));
        let _ = ui.interact(wr, egui::Id::unique(("insp-expr-err", base)), Sense::hover()).on_hover_text(&e);
        app.auto.add(&format!("{base}.exprError"), wr, &e);
    }
    // The editor.
    let er = Rect::from_min_max(pos2(x0 + 76.0, r.min.y + 3.0), pos2(r.max.x - 8.0, r.max.y - 3.0));
    if er.width() < 30.0 {
        return;
    }
    let mut buf: String = ctx.data(|d| d.get_temp(buf_key)).unwrap_or_else(|| ex.text.clone());
    // Asked for by the menu: editing starts on the whole expression, so typing replaces it. Asked
    // again each frame until the editor has the keyboard (a closing menu can take a frame).
    let pending = ctx.data(|d| d.get_temp::<Focus>(focus_id())).filter(|f| f.edit == edit);
    if let Some(f) = pending {
        if f.pass.saturating_add(30) < ctx.cumulative_pass_nr() {
            ctx.data_mut(|d| d.remove::<Focus>(focus_id()));
        } else {
            buf = ex.text.clone();
            let n = buf.chars().count();
            let mut st = egui::text_edit::TextEditState::load(&ctx, edit).unwrap_or_default();
            st.cursor.set_char_range(Some(egui::text::CCursorRange::two(egui::text::CCursor::new(0), egui::text::CCursor::new(n))));
            st.store(&ctx, edit);
            ctx.memory_mut(|m| m.request_focus(edit));
        }
    }
    // Ctrl+Enter sets the expression: taken before the editor, which would make it a new line.
    let commit = ctx.memory(|m| m.has_focus(edit)) && ui.input_mut(|i| i.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter));
    let sp = app.session.prefs.scripting.clone();
    let lines = expr_lines(&ctx, base, prop).max(1);
    let resp = super::expr_editor::editor(
        ui,
        edit,
        &mut buf,
        er,
        super::expr_editor::EditorOpts { prefs: &sp, color: if ex.enabled { t.expr_text } else { t.text_dim }, rows: lines },
        &t,
    );
    app.auto.add_response(&format!("{base}.expression"), &resp, &prop.name);
    if pending.is_some() && resp.has_focus() {
        ctx.data_mut(|d| d.remove::<Focus>(focus_id()));
    }
    if commit {
        resp.surrender_focus();
    }
    if resp.has_focus() && !commit {
        ctx.data_mut(|d| d.insert_temp(buf_key, buf));
    } else {
        if (resp.lost_focus() || commit) && buf.trim_end() != ex.text {
            actions.push(("prop.setExpression".into(), json!({"layer": lid, "prop": uid, "expression": buf.trim_end()})));
        }
        ctx.data_mut(|d| d.remove::<String>(buf_key));
    }
}

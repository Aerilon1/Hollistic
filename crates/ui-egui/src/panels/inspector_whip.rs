//! Hollistic: the inspector's pick whips, which work without the layer
//! timeline. Drag the whip and let go over:
//!
//! - a clip on the Edit timeline (the clip-attributes strip's **parent** whip): that clip becomes
//!   the parent of the clip (and of the other selected clips);
//! - a property in the inspector (an **expression** row's whip): the property's expression
//!   becomes a reference to it (`prop.pickWhip`), into the text being edited when it is.
//!
//! The drag is drawn and dropped by [`finish`], which the Inspector calls once a frame after its
//! page; property targets are the rows the inspector registers through
//! [`whip_target`] (this frame's or the last), clip targets last frame's
//! `edit.clip.<id>.<bar>` automation rects.

use egui::{Pos2, Rect, Sense, Stroke, StrokeKind, pos2};
use serde_json::json;

use crate::EffectcraftApp;
use crate::automation::Registry;
use crate::icons::{self, Icon};
use crate::theme::Tokens;

/// A layer's parent whip: dropped on a clip.
pub const PARENT: u8 = 0;
/// An expression's whip: dropped on a property.
pub const EXPR: u8 = 1;

/// A whip being dragged: (kind, layer, prop uid (0 for the layer's own), start, pass last seen).
#[derive(Clone, Copy, Debug)]
struct Whip {
    kind: u8,
    layer: u64,
    prop: u64,
    start: Pos2,
    seen: u64,
}

fn whip_id() -> egui::Id {
    egui::Id::unique("inspector-pickwhip")
}

/// The layers a parent whip links, taken as its drag starts.
fn layers_id() -> egui::Id {
    egui::Id::unique("inspector-pickwhip-layers")
}

/// The text of an expression being edited when its whip was pressed and the selection in it
/// (characters): the reference goes in there.
pub(crate) type WhipInto = (String, [usize; 2]);

pub(crate) fn into_id(prop: u64) -> egui::Id {
    egui::Id::unique(("inspector-pickwhip-into", prop))
}

/// Whether an inspector whip is being dragged (property rows register as targets then).
pub(crate) fn active(ctx: &egui::Context) -> bool {
    ctx.data(|d| d.get_temp::<Whip>(whip_id())).is_some()
}

/// What a whip button says.
pub(crate) struct WhipText<'a> {
    pub auto: &'a str,
    pub label: &'a str,
    pub hint: &'a str,
}

/// A whip button at `rect`: dragging it starts a whip of `kind` from `layer`'s `prop` (0 for the
/// layer itself); `layers` are the layers a parent whip links.
#[allow(clippy::too_many_arguments)]
pub(crate) fn button(
    ui: &egui::Ui,
    auto: &mut Registry,
    t: &Tokens,
    p: &egui::Painter,
    rect: Rect,
    (kind, layer, prop): (u8, u64, u64),
    layers: &[u64],
    text: WhipText<'_>,
) -> egui::Response {
    let resp = ui.interact(rect, egui::Id::unique(("inspector-whip", kind, layer, prop)), Sense::drag()).on_hover_text(text.hint);
    icons::paint(p, rect.shrink(1.0), Icon::PickWhip, if resp.hovered() || resp.dragged() { t.text } else { t.text_dim });
    auto.add(text.auto, rect, text.label);
    if resp.drag_started() {
        let pass = ui.ctx().cumulative_pass_nr();
        let whip = Whip { kind, layer, prop, start: rect.center(), seen: pass };
        let layers = layers.to_vec();
        ui.ctx().data_mut(|d| {
            d.insert_temp(whip_id(), whip);
            d.insert_temp(layers_id(), layers);
        });
    }
    resp
}

/// The clip under `ptr` on last frame's Edit timeline (`edit.clip.<id>.video|audio|fx`).
fn clip_at(auto: &Registry, ptr: Pos2) -> Option<u64> {
    auto.query("edit.clip.").into_iter().find_map(|e| {
        let rest = e.id.strip_prefix("edit.clip.")?;
        let (id, bar) = rest.split_once('.')?;
        if !matches!(bar, "video" | "audio" | "fx") {
            return None;
        }
        let r = Rect::from_min_size(pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3]));
        r.contains(ptr).then(|| id.parse().ok()).flatten()
    })
}

/// Draw the whip being dragged and, when it is let go, link what it was dropped on. Call once a
/// frame after the inspector's page.
pub(crate) fn finish(app: &mut EffectcraftApp, ctx: &egui::Context) {
    let Some(mut w) = ctx.data(|d| d.get_temp::<Whip>(whip_id())) else { return };
    let pass = ctx.cumulative_pass_nr();
    // A whip whose panel stopped drawing (another page came up mid-drag) is dropped.
    if w.seen.saturating_add(2) < pass {
        ctx.data_mut(|d| d.remove::<Whip>(whip_id()));
        return;
    }
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        ctx.data_mut(|d| {
            d.remove::<Whip>(whip_id());
            d.remove::<WhipInto>(into_id(w.prop));
        });
        return;
    }
    w.seen = pass;
    ctx.data_mut(|d| d.insert_temp(whip_id(), w));
    let t = app.tokens;
    let ptr = ctx.input(|i| i.pointer.latest_pos()).unwrap_or(w.start);
    let fg = ctx.layer_painter(egui::LayerId::new(egui::Order::Foreground, egui::Id::unique("inspector-pickwhip-line")));
    fg.line_segment([w.start, ptr], Stroke::new(1.5, t.accent));
    fg.circle_stroke(ptr, 4.0, Stroke::new(1.5, t.accent));
    let prop_target = whip_targets_at(ctx, ptr);
    let clip_target = (w.kind == PARENT).then(|| clip_at(&app.auto, ptr)).flatten().filter(|l| *l != w.layer);
    if w.kind == EXPR
        && let Some((r, ..)) = &prop_target
    {
        fg.rect_stroke(*r, 0.0, Stroke::new(1.0, t.accent), StrokeKind::Inside);
    }
    if ctx.input(|i| i.pointer.any_down()) {
        return;
    }
    let layers = ctx.data_mut(|d| {
        d.remove::<Whip>(whip_id());
        d.remove_temp::<Vec<u64>>(layers_id())
    });
    let into = (w.kind == EXPR).then(|| ctx.data_mut(|d| d.remove_temp::<WhipInto>(into_id(w.prop)))).flatten();
    let mut actions: Vec<(String, serde_json::Value)> = vec![];
    match w.kind {
        PARENT => {
            if let Some(onto) = clip_target {
                let linked: Vec<u64> = layers.unwrap_or_else(|| vec![w.layer]).into_iter().filter(|l| *l != onto).collect();
                if !linked.is_empty() {
                    actions.push(("layer.setParent".into(), json!({"layers": linked, "parent": onto})));
                }
            }
        }
        _ => {
            if let Some((_, tl, tu, fields)) = prop_target.filter(|(_, _, tu, _)| *tu != w.prop) {
                let mut params = json!({"layer": w.layer, "prop": w.prop, "target": {"layer": tl, "prop": tu}});
                if let Some(d) = fields.iter().position(|r| r.contains(ptr)) {
                    params["target"]["dimension"] = json!(d);
                }
                if ctx.input(|i| i.modifiers.alt) {
                    params["byIndex"] = json!(true);
                }
                if let Some((text, [a, b])) = into {
                    params["expression"] = json!(text);
                    params["range"] = json!([a, b]);
                }
                actions.push(("prop.pickWhip".into(), params));
            }
        }
    }
    for (id, params) in actions {
        if let Err(e) = crate::menus::invoke(app, ctx, &id, params) {
            app.ui.status = e;
        }
    }
}

/// Properties shown in the inspector that a pick whip can be dropped on: (row, layer, prop uid,
/// its value fields per dimension), and the pass they were shown in.
type WhipTargets = (u64, Vec<(Rect, u64, u64, Vec<Rect>)>);

/// The `egui::Id` of the drop targets the inspector registers for a pick-whip drag
/// ([`whip_target`]).
fn whip_targets_id() -> egui::Id {
    egui::Id::unique("tl-pickwhip-targets")
}

/// While a pick whip is being dragged, `layer`'s property `prop` shown at `row` is a target;
/// `dims` are its value fields, one per dimension. (Moved from the layer timeline.)
pub(crate) fn whip_target(ctx: &egui::Context, row: Rect, layer: u64, prop: u64, dims: Vec<Rect>) {
    if !active(ctx) {
        return;
    }
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| {
        let targets = d.get_temp_mut_or_default::<WhipTargets>(whip_targets_id());
        if targets.0 != pass {
            *targets = (pass, vec![]);
        }
        targets.1.push((row, layer, prop, dims));
    });
}

/// The property target under `ptr` registered this pass or the last ([`whip_target`]): (row,
/// layer, prop uid, its value fields).
pub(crate) fn whip_targets_at(ctx: &egui::Context, ptr: Pos2) -> Option<(Rect, u64, u64, Vec<Rect>)> {
    let pass = ctx.cumulative_pass_nr();
    let (p, targets) = ctx.data(|d| d.get_temp::<WhipTargets>(whip_targets_id()))?;
    if p.saturating_add(1) < pass {
        return None;
    }
    targets.into_iter().find(|(r, ..)| r.contains(ptr))
}

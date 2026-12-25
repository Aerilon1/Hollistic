//! Reveal a property in the inspector, where the layer timeline used to
//! twirl a layer open at it. Reveal Expression Errors and a click on the viewer's expression
//! error strip open the page that shows the property (Effect Controls for effects, masks, text
//! options and animators, shapes and camera options; Properties for the rest), open the groups
//! around it and scroll to its row, whose expression row is right under it.

use effectcraft_engine::project::{LayerId, LayerSource};

use crate::EffectcraftApp;
use crate::panels::pages::Page;

/// The property the inspector scrolls to when it next draws it, and the pass it was asked in.
fn target_id() -> egui::Id {
    egui::Id::unique("inspector-reveal-target")
}

/// A reveal not drawn within this many passes (the property isn't on the page) is dropped.
const STALE_PASSES: u64 = 30;

/// The Effect Controls page's scroll.
pub(crate) const EC_SCROLL: &str = "ec-scroll";
/// The Properties page's scroll.
pub(crate) const PROPS_SCROLL: &str = "props-scroll";

/// Show property `prop` of layer `layer` (in the active comp) in the inspector; `select` first
/// makes the layer the only selected one when it isn't selected (the inspector shows the
/// selected clip).
pub(crate) fn reveal_prop(app: &mut EffectcraftApp, ctx: &egui::Context, layer: u64, prop: u64, select: bool) {
    let Some(l) = app.session.active_comp().and_then(|c| c.layer(LayerId(layer))).cloned() else { return };
    let Some(path) = l.props.path_of(prop) else { return };
    let mut groups: Vec<u64> = path.split('/').filter_map(|s| s.strip_prefix('@')?.parse().ok()).collect();
    groups.pop();
    if select && !app.session.state.selected_layers.contains(&LayerId(layer)) {
        let _ = app.session.execute("layer.select", serde_json::json!({"layers": [layer]}));
    }
    if select {
        super::common::unlock_for(app, ctx, LayerId(layer));
    }
    let top = groups.first().and_then(|u| l.props.find_group(*u)).map(|g| g.match_id.clone()).unwrap_or_default();
    let in_text_options = matches!(l.source, LayerSource::Text)
        && groups.get(1).and_then(|u| l.props.find_group(*u)).is_some_and(|g| matches!(g.match_id.as_str(), "pathOptions" | "moreOptions" | "animators"));
    let effect_controls = matches!(top.as_str(), "effects" | "masks" | "contents" | "cameraOptions") || (top == "text" && in_text_options);
    // The groups around it open, in either page's own twirl state.
    for g in &groups {
        app.ui.fx_closed.remove(g);
    }
    app.ui.inspector_open.extend(groups.iter().copied());
    // A search that would hide the row goes.
    ctx.data_mut(|d| d.remove::<String>(super::common::filter_id()));
    // The pass number is read before `data_mut` takes the context's lock; read
    // inside it, the second lock never came and the window froze (Reveal Expression Errors).
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(target_id(), (prop, pass)));
    app.show_page(if effect_controls { Page::EffectControls } else { Page::Properties });
    ctx.request_repaint();
}

/// Scroll Effect Controls to the effect `uid` that was just added: its settings used to
/// land below the panel's edge, under the clip's own, and adding it looked like nothing happened.
pub(crate) fn reveal_effect(app: &mut EffectcraftApp, ctx: &egui::Context, uid: u64) {
    app.ui.fx_closed.remove(&uid);
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(target_id(), (uid, pass)));
    ctx.request_repaint();
}

/// Called by a page for each property row it lays out (`top`..`bottom` on screen, in the page's
/// scrolled `view`, whose [`crate::widgets::PanelScroll`] is kept under `scroll`): when it is the
/// property asked for, scroll so it is in view.
pub(crate) fn scroll_here(ctx: &egui::Context, prop: u64, top: f32, bottom: f32, view: egui::Rect, scroll: &str) {
    let Some((want, pass)) = ctx.data(|d| d.get_temp::<(u64, u64)>(target_id())) else { return };
    if ctx.cumulative_pass_nr().saturating_sub(pass) > STALE_PASSES {
        ctx.data_mut(|d| d.remove::<(u64, u64)>(target_id()));
        return;
    }
    if want != prop {
        return;
    }
    ctx.data_mut(|d| d.remove::<(u64, u64)>(target_id()));
    let id = egui::Id::unique(scroll);
    let (offset, _): (f32, f32) = ctx.data(|d| d.get_temp(id)).unwrap_or_default();
    // Scrolled by [`apply_scroll`] once the panel's scroll has ended this pass (its `end` keeps the
    // offset it began with, which would undo a scroll asked for now).
    let pending = (top - view.min.y + offset, bottom - view.min.y + offset, view.height());
    ctx.data_mut(|d| d.insert_temp(pending_id(scroll), pending));
}

/// The scroll [`scroll_here`] asked for: (top, bottom, view height) in the list's content.
fn pending_id(scroll: &str) -> egui::Id {
    egui::Id::unique(("inspector-reveal-pending", scroll))
}

/// Called by Effect Controls / Properties after its scroll's `end`: scroll to the row [`scroll_here`] found.
pub(crate) fn apply_scroll(ctx: &egui::Context, scroll: &str) {
    let Some((top, bottom, view)) = ctx.data_mut(|d| d.remove_temp::<(f32, f32, f32)>(pending_id(scroll))) else { return };
    crate::widgets::PanelScroll::reveal(ctx, egui::Id::unique(scroll), top, bottom, view);
    ctx.request_repaint();
}

/// While searching, dragging an effect's header counts only the effects shown (`tops`): turn the
/// `effect.reorder` it queued into a place among all of the layer's effects (`fx`), next to the
/// shown effect it was dropped by, so a hidden effect keeps its place.
pub(crate) fn reorder_in_full_list(fx: &[effectcraft_engine::project::PropGroup], tops: &[(u64, f32)], actions: &mut [(String, serde_json::Value)]) {
    for (_, params) in actions.iter_mut().filter(|(id, _)| id == "effect.reorder") {
        let (Some(du), Some(index)) = (params["effect"].as_u64(), params["index"].as_u64()) else { continue };
        let shown: Vec<u64> = tops.iter().map(|t| t.0).filter(|u| *u != du).collect();
        let all: Vec<u64> = fx.iter().map(|g| g.uid).filter(|u| *u != du).collect();
        let at = match shown.get(usize::try_from(index.saturating_sub(1)).unwrap_or(usize::MAX)) {
            Some(next) => all.iter().position(|u| u == next),
            None => shown.last().and_then(|last| all.iter().position(|u| u == last)).map(|i| i + 1),
        };
        if let Some(at) = at {
            params["index"] = serde_json::json!(at + 1);
        }
    }
}

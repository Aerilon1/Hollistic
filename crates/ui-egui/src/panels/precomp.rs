//! Precomposition workflow: the Pre-compose dialog (Leave / Move all attributes, Adjust
//! composition duration, Open New Composition), the Composition Navigator bar above the viewer
//! (the flow of nested comps, click to open).

use crate::i18n::{tr, tr_args};
use effectcraft_engine::project::{ItemId, LayerSource, Project};
use egui::{Color32, Rect, Sense, Stroke, pos2, vec2};
use serde_json::json;

use crate::theme::Tokens;
use crate::{Dialog, EffectcraftApp};

// ---------------------------------------------------------------- flow graph

/// Comps that contain a layer whose source is `cid` (upstream), in project order.
pub fn upstream(project: &Project, cid: ItemId) -> Vec<ItemId> {
    project.comps().filter(|(_, c)| c.layers.iter().any(|l| l.source == LayerSource::Comp { item: cid })).map(|(id, _)| *id).collect()
}

/// Comps used as layer sources in `cid` (downstream), first use first, without repeats.
pub fn downstream(project: &Project, cid: ItemId) -> Vec<ItemId> {
    let mut out = vec![];
    if let Some(c) = project.comp(cid) {
        for l in &c.layers {
            if let LayerSource::Comp { item } = l.source
                && !out.contains(&item)
                && project.comp(item).is_some()
            {
                out.push(item);
            }
        }
    }
    out
}

/// The navigator chain ending at `cid`: walk upstream, preferring comps opened most recently
/// (`open` is the open-comps order), stopping at a root or a cycle.
pub fn chain(project: &Project, cid: ItemId, open: &[ItemId]) -> Vec<ItemId> {
    let mut v = vec![cid];
    let mut cur = cid;
    while v.len() < 32 {
        let ups = upstream(project, cur);
        let Some(next) = open.iter().rev().find(|o| ups.contains(o)).or(ups.first()).copied() else { break };
        if v.contains(&next) {
            break;
        }
        v.push(next);
        cur = next;
    }
    v.reverse();
    v
}

fn name(project: &Project, id: ItemId) -> String {
    project.item(id).map(|i| i.name.clone()).unwrap_or_default()
}

// ---------------------------------------------------------------- Pre-compose dialog

#[derive(Clone, Debug, Default)]
pub struct PrecomposeDraft {
    pub layers: Vec<u64>,
    pub name: String,
    /// "Leave all attributes in" (only one footage/solid/precomp layer).
    pub leave: bool,
    pub can_leave: bool,
    pub layer_name: String,
    pub adjust: bool,
    pub open: bool,
}

/// Open the Pre-compose dialog for the selected (or given) layers.
pub fn open(app: &mut EffectcraftApp, p: &serde_json::Value) -> Result<(), String> {
    let s = &app.session;
    let c = s.active_comp().ok_or("no sequence or composition is open")?;
    let layers: Vec<u64> = match p.get("layers").and_then(|v| v.as_array()) {
        Some(a) => a.iter().filter_map(|v| v.as_u64()).collect(),
        None => s.state.selected_layers.iter().map(|l| l.0).collect(),
    };
    if layers.is_empty() {
        return Err("select the clips to group".into());
    }
    let first = c.layer(effectcraft_engine::project::LayerId(layers[0]));
    let can_leave = layers.len() == 1 && first.is_some_and(|l| l.source.item().is_some());
    let n = s.project.comps().count() + 1;
    let base = if layers.len() == 1 { first.map(|l| format!("{} Group", l.name)) } else { None };
    app.dialog_state.precompose = PrecomposeDraft {
        layers,
        name: base.unwrap_or_else(|| format!("Group {n}")),
        leave: false,
        can_leave,
        layer_name: first.map(|l| l.name.clone()).unwrap_or_default(),
        adjust: false,
        open: true,
    };
    app.dialog = Some(Dialog::Precompose);
    Ok(())
}

/// The `layer.precompose` parameters of the dialog.
pub fn draft_params(d: &PrecomposeDraft) -> serde_json::Value {
    json!({
        "layers": d.layers,
        "name": d.name,
        "mode": if d.leave && d.can_leave { "leave" } else { "move" },
        "adjustDuration": d.adjust && !(d.leave && d.can_leave),
        "open": d.open,
    })
}

pub fn dialog(app: &mut EffectcraftApp, ctx: &egui::Context, t: &Tokens) {
    let mut d = app.dialog_state.precompose.clone();
    let (mut ok, mut cancel) = (false, false);
    super::dialogs::modal(ctx, "Group into One Clip", vec2(520.0, 360.0), t, |ui| {
        ui.horizontal(|ui| {
            ui.label(tr("New timeline name:"));
            let r = ui.add(egui::TextEdit::singleline(&mut d.name).desired_width(260.0));
            crate::widgets::focus_on_open(ui.ctx(), &r, &d.name);
            app.auto.add("dialog.precompose.name", r.rect, "New timeline name");
        });
        ui.add_space(10.0);
        ui.add_enabled_ui(d.can_leave, |ui| {
            let r = ui.radio_value(&mut d.leave, true, tr_args("Leave all attributes in \"{}\"", &[&d.layer_name]));
            app.auto.add("dialog.precompose.leave", r.rect, "Leave all attributes");
            ui.label(
                egui::RichText::new(format!(
                    "Use this option to create a new nested timeline with only \"{}\" in it. The new timeline will become the source of the current clip.",
                    d.layer_name
                ))
                .color(t.text_dim)
                .size(11.0),
            );
        });
        ui.add_space(6.0);
        let r = ui.radio_value(&mut d.leave, false, "Move all attributes into the new timeline");
        app.auto.add("dialog.precompose.move", r.rect, "Move all attributes");
        ui.label(
            egui::RichText::new(tr("Use this option to place the currently selected clips together into a new nested timeline.")).color(t.text_dim).size(11.0),
        );
        ui.add_space(4.0);
        ui.add_enabled_ui(!d.leave, |ui| {
            let r = crate::widgets::labelled_checkbox(ui, &mut d.adjust, tr("Adjust timeline duration to the time span of the selected clips"));
            app.auto.add("dialog.precompose.adjust", r.rect, "Adjust timeline duration");
        });
        ui.add_space(8.0);
        let r = crate::widgets::labelled_checkbox(ui, &mut d.open, tr("Open New Timeline"));
        app.auto.add("dialog.precompose.open", r.rect, "Open New Timeline");
        ui.add_space(14.0);
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            // A pre-comp needs a name: OK waits for one.
            let named = !d.name.trim().is_empty();
            let r = ui.add_enabled(named, egui::Button::new(egui::RichText::new(tr("   OK   ")).color(Color32::WHITE)).fill(t.accent));
            app.auto.add("dialog.precompose.ok", r.rect, "OK");
            ok = r.clicked();
            let r = ui.button(tr("Cancel"));
            app.auto.add("dialog.precompose.cancel", r.rect, "Cancel");
            cancel = r.clicked();
        });
    });
    app.dialog_state.precompose = d.clone();
    if (ok || super::dialogs::ui_enter(ctx)) && !d.name.trim().is_empty() {
        // In the Edit view the clip wording (History: "Group into One Clip").
        let cmd = super::edit_timeline::clip_command(app, "layer.precompose");
        if let Err(e) = app.session.execute(cmd, draft_params(&d)) {
            app.ui.status = e.to_string();
        }
        cancel = true;
    }
    if cancel {
        app.dialog = None;
    }
}

// ---------------------------------------------------------------- navigator

/// Height of the Composition Navigator bar.
pub const NAV_H: f32 = 22.0;

/// Whether the active comp has a flow to show (it is nested somewhere or nests others).
pub fn has_flow(app: &EffectcraftApp) -> bool {
    app.session.active_comp_id().is_some_and(|c| !upstream(&app.session.project, c).is_empty() || !downstream(&app.session.project, c).is_empty())
}

/// The Composition Navigator bar: the upstream chain › active comp › (dim) its precomps.
pub fn navigator(app: &mut EffectcraftApp, ui: &mut egui::Ui, rect: Rect) {
    let t = app.tokens;
    let Some(cid) = app.session.active_comp_id() else { return };
    let p = ui.painter().with_clip_rect(rect);
    p.rect_filled(rect, 0.0, t.panel_bg);
    p.line_segment([rect.left_bottom(), rect.right_bottom()], Stroke::new(1.0, t.separator));
    let proj = app.session.project.clone();
    let ch = chain(&proj, cid, &app.session.state.open_comps);
    let down = downstream(&proj, cid);
    let mut x = rect.min.x + 10.0;
    let cy = rect.center().y;
    let mut open: Option<ItemId> = None;
    let items: Vec<(ItemId, bool)> = ch.iter().map(|c| (*c, false)).chain(down.iter().take(1).map(|c| (*c, true))).collect();
    for (i, (id, downstream_item)) in items.iter().enumerate() {
        if i > 0 {
            crate::icons::paint(&p, Rect::from_center_size(pos2(x + 6.0, cy), vec2(8.0, 8.0)), crate::icons::Icon::ChevronRight, t.text_faint);
            x += 16.0;
        }
        let active = *id == cid;
        let label = name(&proj, *id);
        let col = if active {
            t.tab_text_active
        } else if *downstream_item {
            t.text_faint
        } else {
            t.text_dim
        };
        let g = p.layout_no_wrap(label.clone(), Tokens::ui(11.5), col);
        let r = Rect::from_min_size(pos2(x, rect.min.y + 2.0), vec2(g.size().x + 12.0, rect.height() - 4.0));
        let resp = ui.interact(r, egui::Id::unique(("comp-nav", id.0)), Sense::click());
        if active {
            p.rect_filled(r, 3.0, t.row_selected);
        } else if resp.hovered() {
            p.rect_filled(r, 3.0, t.hover);
        }
        p.galley(pos2(r.min.x + 6.0, cy - g.size().y / 2.0), g, col);
        app.auto.add(&format!("viewer.navigator.{}", id.0), r, &label);
        if resp.clicked() && !active {
            open = Some(*id);
        }
        x = r.max.x + 2.0;
    }
    if let Some(id) = open {
        app.session.open_comp(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_engine::Session;

    #[test]
    fn flow_chain_and_precompose_dialog_params() {
        let mut s = Session::default();
        s.execute("comp.new", json!({"name": "Main", "width": 200, "height": 100, "frameRate": 25, "duration": 2})).unwrap();
        let main = s.active_comp_id().unwrap();
        let l = s.execute("layer.newSolid", json!({"color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap();
        let r = s.execute("layer.precompose", json!({"layers": [l], "name": "Mid", "open": true})).unwrap();
        let mid = ItemId(r["comp"].as_u64().unwrap());
        let l2 = s.project.comp(mid).unwrap().layers[0].id.0;
        let r = s.execute("layer.precompose", json!({"layers": [l2], "name": "Inner", "open": true})).unwrap();
        let inner = ItemId(r["comp"].as_u64().unwrap());
        assert_eq!(upstream(&s.project, inner), vec![mid]);
        assert_eq!(downstream(&s.project, main), vec![mid]);
        assert_eq!(chain(&s.project, inner, &s.state.open_comps), vec![main, mid, inner]);
        assert_eq!(chain(&s.project, main, &[]), vec![main]);

        let mut app = EffectcraftApp::new(s);
        app.session.open_comp(main);
        let top = app.session.active_comp().unwrap().layers[0].id.0;
        app.session.execute("layer.select", json!({"layers": [top]})).unwrap();
        open(&mut app, &json!({})).unwrap();
        assert_eq!(app.dialog, Some(Dialog::Precompose));
        let d = &mut app.dialog_state.precompose;
        assert!(d.can_leave);
        d.leave = true;
        d.adjust = true;
        let p = draft_params(d);
        assert_eq!(p["mode"], "leave");
        assert_eq!(p["adjustDuration"], false);
        d.leave = false;
        assert_eq!(draft_params(d)["mode"], "move");
        assert_eq!(draft_params(d)["adjustDuration"], true);
    }
}

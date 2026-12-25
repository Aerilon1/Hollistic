use effectcraft_engine::project::LayerId;

use super::{EffectcraftApp, Layer, Node, ParamUi, PropGroup, Value, json};

pub(super) type Actions = Vec<(String, serde_json::Value)>;

pub(super) const ROW: f32 = 20.0;

pub(super) const DIAL_ROW: f32 = 64.0;

// The effect title starts at 44 pt. Each level's names sit one tree step farther in;
// reserve the same icon gutter for properties and groups so sibling names align.
pub(super) const PARAM_NAME_X: f32 = 58.0;

pub(super) const TREE_INDENT: f32 = 14.0;

/// Selecting any descendant activates its owning effect without replacing the property
/// selection used by keyframe editing, copy and delete.
pub(super) fn effect_active(g: &PropGroup, layer: effectcraft_engine::project::LayerId, selected: &[(effectcraft_engine::project::LayerId, u64)]) -> bool {
    fn contains(g: &PropGroup, uid: u64, depth: usize) -> bool {
        if g.uid == uid {
            return true;
        }
        if depth >= 16 {
            return false;
        }
        g.children.iter().any(|n| n.uid() == uid || matches!(n, Node::Group(child) if contains(child, uid, depth + 1)))
    }
    selected.iter().any(|(l, uid)| *l == layer && contains(g, *uid, 0))
}

pub(super) fn selected_layer(app: &EffectcraftApp) -> Option<Layer> {
    let comp = app.session.active_comp()?;
    let id = app.session.state.selected_layers.first()?;
    comp.layer(*id).cloned()
}

fn lock_id() -> egui::Id {
    egui::Id::unique("effectControls.lock")
}

/// The layer the panel is locked to, while its composition is the active
/// one and it still exists (else the panel follows the selection).
/// Stored in egui context temp data so `state.rs` stays untouched.
pub(super) fn locked_layer(app: &EffectcraftApp, ctx: &egui::Context) -> Option<Layer> {
    let (epoch, comp, layer): (u64, u64, u64) = ctx.data(|d| d.get_temp(lock_id()))?;
    if app.session.script_ui.project_epoch != epoch || app.session.active_comp_id()?.0 != comp {
        return None;
    }
    app.session.active_comp()?.layer(LayerId(layer)).cloned()
}

/// Let the panel follow the selection again when it is locked to a layer other than `layer`.
pub(super) fn unlock_for(app: &EffectcraftApp, ctx: &egui::Context, layer: LayerId) {
    if locked_layer(app, ctx).is_some_and(|l| l.id != layer) {
        ctx.data_mut(|d| d.remove_temp::<(u64, u64, u64)>(lock_id()));
    }
}

/// Lock the panel to the layer it shows, or let it follow the selection.
pub(super) fn toggle_lock(app: &EffectcraftApp, ctx: &egui::Context) {
    let next = match (locked_layer(app, ctx), selected_layer(app), app.session.active_comp_id()) {
        (None, Some(l), Some(c)) => Some((app.session.script_ui.project_epoch, c.0, l.id.0)),
        _ => None,
    };
    ctx.data_mut(|d| {
        if let Some(v) = next {
            d.insert_temp(lock_id(), v);
        } else {
            d.remove_temp::<(u64, u64, u64)>(lock_id());
        }
    });
}

/// An effect was just applied (`effect.apply` / `effect.applyLast` with `params`): Effect
/// Controls comes up (opened if closed, brought to the front, the focus left where it is) on the
/// layer the effect went to, with the new effect selected, as in After Effects.
pub fn reveal_applied(app: &mut EffectcraftApp, ctx: &egui::Context, params: &serde_json::Value) {
    // `effect.apply` selects the new effect on (the last of) the layers it went to.
    let target = app.session.state.selected_props.last().map(|(l, _)| *l);
    if let Some(l) = target
        && !app.session.state.selected_layers.contains(&l)
        && params.get("comp").is_none()
        && app.session.active_comp().is_some_and(|c| c.layer(l).is_some())
    {
        // Show that layer (dropped on an unselected one), keeping the new effect selected.
        let props = app.session.state.selected_props.clone();
        match app.session.execute("layer.select", json!({"layers": [l.0]})) {
            Ok(_) => app.session.state.selected_props = props,
            Err(e) => app.ui.status = e.to_string(),
        }
    }
    app.raise_page(crate::dock::Page::EffectControls);
    if let Some((_, uid)) = app.session.state.selected_props.last().copied() {
        super::reveal::reveal_effect(app, ctx, uid);
    }
}

/// After Effects asks for an effect's file as it applies it (Apply Color LUT opens the file
/// dialog for its LUT). For the instances `effect.apply` made (`applied`, its result), open the
/// file dialog for their first empty file parameter and set the file on each; cancelling
/// leaves the effect without one. Does nothing without a file dialog (tests, agents).
pub fn choose_files_after_apply(app: &mut EffectcraftApp, applied: &serde_json::Value) {
    let Some(pick) = app.hooks.pick_files.as_ref() else { return };
    let Some(comp) = app.session.active_comp() else { return };
    let uids: Vec<u64> = applied.get("effects").and_then(|v| v.as_array()).map(|a| a.iter().filter_map(|v| v.as_u64()).collect()).unwrap_or_default();
    let mut targets = vec![];
    let mut filters: Vec<String> = vec![];
    for uid in uids {
        for l in &comp.layers {
            let Some(g) = l.props.find_group(uid) else { continue };
            let mut found = None;
            g.walk("", &mut |_, pr| {
                if found.is_none()
                    && let ParamUi::File { filters } = &pr.ui
                    && matches!(&pr.value, Value::Str(s) if s.trim().is_empty())
                {
                    found = Some((pr.uid, filters.clone()));
                }
            });
            if let Some((prop, f)) = found {
                targets.push((l.id.0, prop));
                filters = f;
            }
        }
    }
    if targets.is_empty() {
        return;
    }
    let exts: Vec<&str> = filters.iter().map(String::as_str).collect();
    let Some(path) = pick(&exts).into_iter().next() else { return };
    for (layer, prop) in targets {
        if let Err(e) = app.session.execute("prop.set", json!({"layer": layer, "prop": prop, "value": path})) {
            app.ui.status = e.to_string();
        }
    }
}

/// An undo-merge key for one gesture on `id`: a new key each time a drag starts, so separate
/// drags are separate undo steps while one drag is one step.
pub(crate) fn gesture_key(ui: &egui::Ui, id: egui::Id, started: bool) -> String {
    let kid = id.with("gesture");
    let n: u64 = if started {
        let n = ui.data(|d| d.get_temp::<u64>(kid)).unwrap_or(0) + 1;
        ui.data_mut(|d| d.insert_temp(kid, n));
        n
    } else {
        ui.data(|d| d.get_temp::<u64>(kid)).unwrap_or(0)
    };
    format!("{id:?}-{n}")
}

/// Hollistic: the inspector's search field's text.
pub(crate) fn filter_id() -> egui::Id {
    egui::Id::unique("effectControls.filter")
}

/// The search, trimmed and in lower case (empty: everything shows).
pub(super) fn filter(ctx: &egui::Context) -> String {
    ctx.data(|d| d.get_temp::<String>(filter_id())).unwrap_or_default().trim().to_lowercase()
}

/// Whether `name` has the search `q` (lower case) in it; everything matches an empty one.
pub(super) fn name_matches(name: &str, q: &str) -> bool {
    q.is_empty() || name.to_lowercase().contains(q)
}

/// Whether group `g` or anything in it (a shown property, a group) has the search `q` in its name.
pub(super) fn group_matches(g: &PropGroup, q: &str, depth: usize) -> bool {
    q.is_empty()
        || name_matches(&g.name, q)
        || (depth < 16
            && g.children.iter().any(|n| match n {
                Node::Prop(p) => !matches!(p.ui, ParamUi::Hidden) && name_matches(&p.name, q),
                Node::Group(sg) => group_matches(sg, q, depth + 1),
            }))
}

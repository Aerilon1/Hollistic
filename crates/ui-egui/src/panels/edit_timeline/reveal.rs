//! Reveals in a sequence's Edit view. What the layer timeline answered by
//! twirling a layer open and scrolling to a property (Effect Controls' and the Properties panel's
//! double-click on a name, the viewer's expression error strip, Reveal Expression Errors, U, the
//! P / S / R / T / A / E / F reveal keys, a mask's reveal) opens the clip's keyframe lane here and
//! scrolls the Edit timeline to the property's row.
//! Hollistic: a stopwatch that starts animating a setting opens its clip's lane too
//! ([`reveal_new_animation`]).
//!
//! The keyframe lane shows the selected clips' animated properties only: a reveal on clips that
//! aren't selected changes nothing here, and a reveal key (P, T…) of a setting without keys says
//! so in the status bar.

use std::collections::HashMap;

use super::*;
use crate::state::ScrollTo;

const NO_KEYS: &str = "No keyframes on that setting yet";
const NO_CLIP: &str = "Select a clip to see its keyframes";

/// Whether an animated property (its top group's match id, its own match id, whether it has an
/// expression) is one a reveal key names (`timeline.reveal.<kind>`). Kinds that name no single
/// property (`selected`, `animated`, `paint`…) take any.
pub(super) fn kind_matches(top: &str, id: &str, expr: bool, kind: &str) -> bool {
    let transform = |ids: &[&str]| top == "transform" && ids.contains(&id);
    match kind {
        "position" => transform(&["position", "positionX", "positionY", "positionZ"]),
        "scale" => transform(&["scale"]),
        "rotation" => transform(&["rotation", "rotationX", "rotationY", "orientation"]),
        "opacity" => transform(&["opacity"]),
        "anchor" => transform(&["anchor"]),
        "effects" => top == "effects",
        "masks" => top == "masks",
        "maskPath" => top == "masks" && id == "path",
        "maskOpacity" => top == "masks" && id == "opacity",
        "feather" => top == "masks" && id == "feather",
        "levels" | "waveform" => top == "audio",
        "timeRemap" => id == "timeRemap",
        "expressions" => expr,
        _ => true,
    }
}

/// Each animated property of `l` by uid: its top group's match id (empty at the top of the
/// tree), its own match id and whether it has an expression.
fn prop_info(l: &Layer) -> HashMap<u64, (String, String, bool)> {
    let mut out = HashMap::new();
    for p in l.props.props().filter(|p| !p.keys.is_empty()) {
        out.insert(p.uid, (String::new(), p.match_id.clone(), p.has_expression()));
    }
    for g in l.props.groups() {
        g.walk("", &mut |_, p| {
            if !p.keys.is_empty() {
                out.insert(p.uid, (g.match_id.clone(), p.match_id.clone(), p.has_expression()));
            }
        });
    }
    out
}

/// The reveal keys (`timeline.reveal.<kind>`, `timeline.revealAdd.<kind>`) in the Edit view: the
/// selected clips' keyframe lanes open where they have such a property, and the timeline scrolls
/// to the first one. A plain key (not `add`, Shift) says in the status bar when there is nothing to
/// show. Nothing outside a sequence.
pub fn reveal_kind(app: &mut EffectcraftApp, kind: &str, add: bool) {
    if !edit_view(app) {
        return;
    }
    let Some(comp) = app.session.active_comp_arc() else { return };
    let sel: Vec<LayerId> = app.session.state.selected_layers.clone();
    if sel.is_empty() {
        if !add {
            app.ui.status = crate::i18n::tr(NO_CLIP).to_string();
        }
        return;
    }
    let mut first = None;
    for id in sel.iter().take(key_lane::MAX_BLOCKS) {
        let Some(l) = comp.layer(*id) else { continue };
        let info = prop_info(l);
        let hit = key_lane::animated_props(l).into_iter().find(|r| info.get(&r.uid).is_some_and(|(top, m, e)| kind_matches(top, m, *e, kind)));
        if let Some(r) = hit {
            app.ui.timeline.key_lanes.insert(id.0);
            first = first.or(Some(r.uid));
        }
    }
    match first {
        Some(u) => app.ui.timeline.scroll_to = Some(ScrollTo::Property(u)),
        None if !add => app.ui.status = crate::i18n::tr(NO_KEYS).to_string(),
        None => {}
    }
}

/// A reveal of properties (`timeline.revealProps`, `timeline.revealMask`) in the Edit view: the
/// selected clips among `layers` open their keyframe lanes and the timeline scrolls to the first
/// of `props` that has a row there (else to the clips). Commands reveal too (a new shape's
/// contents…), so this changes neither the selection nor the status bar.
pub fn reveal_props(app: &mut EffectcraftApp, layers: &[u64], props: &[u64]) {
    if !edit_view(app) {
        return;
    }
    let Some(comp) = app.session.active_comp_arc() else { return };
    let sel = &app.session.state.selected_layers;
    let targets: Vec<u64> = layers.iter().copied().filter(|l| sel.contains(&LayerId(*l))).collect();
    let mut first = None;
    let mut opened = false;
    for id in targets.iter().take(key_lane::MAX_BLOCKS) {
        let Some(l) = comp.layer(LayerId(*id)) else { continue };
        let rows = key_lane::animated_props(l);
        if rows.is_empty() {
            continue;
        }
        app.ui.timeline.key_lanes.insert(*id);
        opened = true;
        if first.is_none() {
            first = props.iter().copied().find(|u| rows.iter().any(|r| r.uid == *u));
        }
    }
    if let Some(u) = first {
        app.ui.timeline.scroll_to = Some(ScrollTo::Property(u));
    } else if opened {
        app.ui.timeline.scroll_to = Some(ScrollTo::Layer);
    }
}

/// Hollistic: after a stopwatch turned animation on (`prop.toggleAnimation` returned true), the
/// keyframe lanes of the clips it keyed open, unless they are open already: `layer` of `params`
/// (else the selected clips) and, with `selected`, the other selected clips that got the same
/// setting's keyframe. Only clips whose lanes can show (selected, with keyframes) open; the
/// timeline scrolls to the setting's row only when a lane opened, so a stopwatch click in a lane
/// that is already open doesn't move the view.
pub fn reveal_new_animation(app: &mut EffectcraftApp, params: &Value) {
    let asked = params.get("layer").and_then(Value::as_u64);
    let all_selected = asked.is_none() || params.get("selected").and_then(Value::as_bool) == Some(true);
    let mut layers: Vec<u64> = asked.into_iter().collect();
    if all_selected {
        layers.extend(app.session.state.selected_layers.iter().map(|l| l.0).filter(|l| Some(*l) != asked));
    }
    layers.retain(|l| !app.ui.timeline.key_lanes.contains(l));
    if layers.is_empty() {
        return;
    }
    let props: Vec<u64> = params.get("prop").and_then(Value::as_u64).into_iter().collect();
    reveal_props(app, &layers, &props);
}

/// `ui.keys.reveal` for agents. Clip `layer` of the active sequence is
/// selected (alone, unless it is already among the clips whose lanes show), its keyframe lane
/// opens, the Timeline comes to the front and scrolls to `prop`'s row (else to the clip). An error
/// says why nothing can show: not a sequence, no such clip, no keyframes on the clip or on `prop`.
pub fn reveal_for_agent(app: &mut EffectcraftApp, layer: u64, prop: Option<u64>) -> Result<(), String> {
    if !edit_view(app) {
        return Err("the active composition has no tracks (sequence.convert gives it some)".into());
    }
    let comp = app.session.active_comp_arc().ok_or("no composition is open")?;
    let l = comp.layer(LayerId(layer)).ok_or_else(|| format!("no clip {layer} in the active sequence"))?;
    let rows = key_lane::animated_props(l);
    if rows.is_empty() {
        return Err(format!("clip {layer} has no keyframes (its keyframe lane shows animated settings only)"));
    }
    if let Some(u) = prop
        && !rows.iter().any(|r| r.uid == u)
    {
        return Err(format!("setting @{u} of clip {layer} has no keyframes, so the keyframe lane has no row for it"));
    }
    let shown = app.session.state.selected_layers.iter().take(key_lane::MAX_BLOCKS).any(|id| id.0 == layer);
    if !shown {
        app.session.execute("layer.select", json!({"layers": [layer]})).map_err(|e| e.to_string())?;
    }
    app.ui.timeline.key_lanes.insert(layer);
    app.ui.timeline.scroll_to = Some(match prop {
        Some(u) => ScrollTo::Property(u),
        None => ScrollTo::Layer,
    });
    app.show_panel(crate::dock::PanelKind::Timeline);
    Ok(())
}

/// The animated properties inside mask `mask` of layer `layer` (a mask's reveal).
pub fn mask_props(comp: &Comp, layer: u64, mask: u64) -> Vec<u64> {
    let mut out = vec![];
    if let Some(g) = comp.layer(LayerId(layer)).and_then(|l| l.masks()).and_then(|m| m.groups().find(|g| g.uid == mask)) {
        g.walk("", &mut |_, p| {
            if !p.keys.is_empty() {
                out.push(p.uid);
            }
        });
    }
    out
}

/// The scroll (content y, unscrolled) that shows the row of property `uid` in the open lanes
/// `blocks` (placed at `gap_y`), with the clip's track above it when both fit in `height`.
pub(super) fn scroll_for(rows: &[Row], blocks: &[key_lane::Block], gap_y: &[f32], uid: u64, height: f32) -> Option<f32> {
    blocks.iter().zip(gap_y).find_map(|(b, y)| {
        let j = b.props.iter().position(|r| r.uid == uid).filter(|_| b.open)?;
        let row_y = y + key_lane::STRIP_H + j as f32 * key_lane::KEY_ROW_H;
        let track_y = row_of(rows, b.kind, b.lane, 0).map_or(*y, |r| r.y0);
        let bottom = row_y + key_lane::KEY_ROW_H;
        Some(if bottom - track_y <= height { track_y } else { bottom - height })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reveal_kinds_name_their_properties() {
        assert!(kind_matches("transform", "position", false, "position"));
        assert!(kind_matches("transform", "positionX", false, "position"));
        assert!(!kind_matches("transform", "opacity", false, "position"));
        assert!(!kind_matches("masks", "opacity", false, "opacity"), "T is the clip's opacity");
        assert!(kind_matches("masks", "opacity", false, "maskOpacity"));
        assert!(kind_matches("effects", "blurriness", false, "effects"));
        assert!(kind_matches("", "timeRemap", false, "timeRemap"));
        assert!(kind_matches("text", "x", true, "expressions") && !kind_matches("text", "x", false, "expressions"));
        assert!(kind_matches("audio", "levels", false, "levels"));
        assert!(kind_matches("transform", "scale", false, "selected"), "a kind without one property takes any");
    }
}

//! The control channel's methods for the Edit timeline, the keyframe lane, the
//! Inspector and Curves, which replace the layer timeline's `ui.timeline.locate` and its
//! `timeline.layer.*`, `timeline.prop.*`, `timeline.key.*`… element ids:
//!
//! - `ui.edit.locate {clip, time?}`: a point on the clip's bar in the Edit timeline;
//! - `ui.keys.reveal {clip, prop? | path?, time?}`: select the clip, open its keyframe lane and
//!   reply with the lane's strip (or the property's row), its rows and its drawn keys;
//! - `ui.inspector.reveal {clip, prop | path}`: show the Inspector page that draws the property,
//!   scrolled to its row;
//! - `ui.curves.show {tab?, clip?, prop? | path?}`: Curves on its Graph or Ease tab, showing the
//!   clip's (or the one property's) curves.
//!
//! The old method and ids answer with an error that names what replaced them ([`removed`]),
//! instead of waiting for an element that will never be drawn.

use effectcraft_engine::project::LayerId;
use serde_json::{Value, json};

use super::{Outcome, err, ok};
use crate::EffectcraftApp;
use crate::automation::Element;
use crate::panels::curves::CurvesTab;

/// The layer timeline's automation-id families (prefixes), each with what replaced it. The
/// table in `docs/control-protocol.md` ("Ids that went with the layer timeline") is the same.
pub const REMOVED: &[(&str, &str)] = &[
    (
        "timeline.layer.",
        "the clip's bars `edit.clip.<id>.video` / `.audio` / `.fx` (ui.edit.locate) and `edit.clip.<id>.name`, its keyframe lane `edit.keys.<id>.toggle` (ui.keys.reveal), and the Inspector's `clipInspector.…` (switches, blend, parent, track matte, label)",
    ),
    (
        "timeline.prop.",
        "the Inspector's `effectControls.prop.<uid>.…` or `properties.prop.<uid>.…` (ui.inspector.reveal finds the row) and the keyframe lane's `edit.keys.<id>.prop.<uid>` (ui.keys.reveal)",
    ),
    ("timeline.key.", "the keyframe lane's `edit.keys.<id>.key.<uid>.<frame>` (ui.keys.reveal lists them)"),
    ("timeline.group.", "the Inspector's `effectControls.group.<uid>.…` (an effect's: `effectControls.effect.<uid>.…`)"),
    ("timeline.graph", "Curves' `curves.graph.…` (ui.curves.show)"),
    ("timeline.ruler", "`edit.ruler`"),
    ("timeline.cti", "`edit.ruler`"),
    ("timeline.timecode", "`edit.timecode`"),
    ("timeline.zoom", "the Edit toolbar's Fit (`edit.toolbar.fit`) and the = / - keys (timeline.zoomIn, timeline.zoomOut)"),
    ("timeline.navigator", "the Edit toolbar's Fit (`edit.toolbar.fit`) and the = / - keys (timeline.zoomIn, timeline.zoomOut)"),
    (
        "timeline.header.",
        "the Edit timeline's own ids: `edit.track.…`, `edit.toolbar.…`, `edit.timeline.area`, `edit.timeline.vscroll` and a clip's right-click menu",
    ),
    ("timeline.column", "nothing: the Edit timeline has no columns (the Inspector shows a clip's settings)"),
    ("timeline.search", "the Inspector's Find a setting (`effectControls.filter`)"),
    ("timeline.sourceName", "nothing: a clip shows its own name (`edit.clip.<id>.name`)"),
    ("timeline.toggleSwitchesModes", "the Inspector's `clipInspector.…` (switches and blend mode)"),
    ("timeline.layerMarquee", "`edit.timeline.area` (a drag there draws a selection box)"),
    ("timeline.workArea", "nothing: the Edit timeline exports the whole sequence or its in / out marks"),
    ("timeline.outlineScroll", "`edit.timeline.vscroll`"),
    ("timeline.scroll", "`edit.timeline.vscroll`"),
    ("timeline.hand", "`edit.timeline.area`"),
    ("timeline.dropTarget", "`edit.timeline.area` (drop footage on a track)"),
    ("timeline.replaceSourceTarget", "an Alt-drag onto the clip's bar `edit.clip.<id>.video`"),
    ("timeline.context.", "a clip's right-click menu (`ui.click {id: \"edit.clip.<id>.video\", button: \"right\"}`)"),
    ("timeline.layerMenu", "a clip's right-click menu (`ui.click {id: \"edit.clip.<id>.video\", button: \"right\"}`)"),
    ("timeline.marker.", "the Edit ruler's markers and the Markers panel"),
    ("edit.toolbar.view.", "nothing: every composition shows on tracks"),
];

/// The error for an automation id (or a `ui.elements` prefix) of the removed layer timeline,
/// naming what replaced it; `None` for any other id.
pub fn removed(id: &str) -> Option<String> {
    REMOVED.iter().find(|(old, _)| id.starts_with(old)).map(|(old, new)| format!("`{id}` went with the layer timeline (`{old}…`); use {new}"))
}

/// The error for the layer timeline's `ui.timeline.locate`.
pub(super) fn timeline_locate_removed() -> Outcome {
    err(
        "`ui.timeline.locate` went with the layer timeline; use `ui.edit.locate {clip, time?}` (a clip's bar in the Edit timeline), `ui.keys.reveal` (its keyframe lane) or `ui.inspector.reveal` (a setting's row)",
    )
}

/// The clip a request names: `clip` (or `layer`): a layer id, `"#n"` or a name, in the active
/// composition.
fn clip_param(app: &mut EffectcraftApp, p: &Value) -> Result<u64, String> {
    let v = p.get("clip").or_else(|| p.get("layer")).filter(|v| !v.is_null()).ok_or("need `clip` (a clip's layer id, \"#n\" or name)")?;
    if let Some(id) = v.as_u64() {
        return Ok(id);
    }
    let tree = app.session.execute("layer.tree", json!({"layer": v, "depth": 0})).map_err(|e| e.to_string())?;
    tree.get("id").and_then(Value::as_u64).ok_or_else(|| format!("no clip {v}"))
}

/// The property a request names on clip `layer`: `prop` (a uid, or a path string) or `path`
/// (`transform/position`, `effects/#1/blurriness`, `@uid`), resolved by `prop.get`: its uid and
/// `prop.get`'s reply. `None` when the request names none.
fn prop_param(app: &mut EffectcraftApp, layer: u64, p: &Value) -> Result<Option<(u64, Value)>, String> {
    let prop = p.get("prop").filter(|v| !v.is_null());
    let path = p.get("path").filter(|v| !v.is_null());
    let mut q = json!({"layer": layer});
    match (prop, path) {
        (None, None) => return Ok(None),
        (_, Some(path)) => q["path"] = path.clone(),
        (Some(v), None) if v.is_string() => q["path"] = v.clone(),
        (Some(v), None) => q["prop"] = v.clone(),
    }
    let r = app.session.execute("prop.get", q).map_err(|e| e.to_string())?;
    let uid = r.get("uid").and_then(Value::as_u64).ok_or("the property has no uid")?;
    Ok(Some((uid, r)))
}

/// Element `id` as the most recent frame drew it.
fn find<'a>(app: &'a EffectcraftApp, id: &str) -> Option<&'a Element> {
    app.auto.latest().iter().find(|e| e.id == id)
}

/// The centre of element `e`.
fn centre(e: &Element) -> (f32, f32) {
    (e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

/// `{id, label, x, y}` of each element whose id starts with `prefix`, except those ending in one
/// of `skip`.
fn listed(app: &EffectcraftApp, prefix: &str, skip: &[&str]) -> Vec<Value> {
    app.auto
        .latest()
        .iter()
        .filter(|e| e.id.starts_with(prefix) && !skip.iter().any(|s| e.id.ends_with(s)))
        .map(|e| {
            let (x, y) = centre(e);
            json!({"id": e.id, "label": e.label, "x": x, "y": y})
        })
        .collect()
}

/// A request's `time` (comp seconds), when it is a number.
fn time_param(p: &Value) -> Option<f64> {
    p.get("time").and_then(Value::as_f64).filter(|t| t.is_finite())
}

/// `ui.edit.locate {clip, time?}`: the point on the clip's bar in the Edit timeline (its picture,
/// else its sound, else its FX-lane bar) at comp time `time` on the ruler, else the bar's centre,
/// and the bar's id. Retries while the bar isn't drawn.
pub(super) fn edit_locate(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let layer = match clip_param(app, p) {
        Ok(l) => l,
        Err(e) => return err(e),
    };
    match crate::panels::timeline_core::locate(app, layer, time_param(p)) {
        Some((x, y, id)) => ok(json!({"x": x, "y": y, "id": id})),
        None => Outcome::Retry(format!("clip {layer} isn't on screen in the Edit timeline (timeline.scrollToLayer scrolls to the selected clip)")),
    }
}

/// `ui.keys.reveal {clip, prop? | path?, time?}`: selects the clip (unless its lane shows
/// already), opens its keyframe lane and scrolls to it, then replies with the point on the
/// lane's strip (or on the property's row) at `time`, else the row's centre; the row's id, the
/// lane's twirl, its property rows and the keys drawn on the row (the strip's merged keys without
/// a property).
pub(super) fn keys_reveal(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let layer = match clip_param(app, p) {
        Ok(l) => l,
        Err(e) => return err(e),
    };
    let prop = match prop_param(app, layer, p) {
        Ok(v) => v.map(|(uid, _)| uid),
        Err(e) => return err(e),
    };
    let row = match prop {
        Some(u) => format!("edit.keys.{layer}.prop.{u}"),
        None => format!("edit.keys.{layer}.strip"),
    };
    let open = app.ui.timeline.key_lanes.contains(&layer) && app.session.state.selected_layers.contains(&LayerId(layer));
    let found = find(app, &row).map(centre);
    let (Some((cx, cy)), true) = (found, open) else {
        return match crate::panels::edit_timeline::reveal_for_agent(app, layer, prop) {
            Ok(()) => Outcome::Retry(format!("the keyframe lane of clip {layer} isn't drawn yet")),
            Err(e) => err(e),
        };
    };
    let x = match time_param(p) {
        Some(t) => match crate::panels::timeline_core::ruler_x(app, t) {
            Some(x) => x,
            None => return Outcome::Retry("the Edit ruler isn't drawn yet".into()),
        },
        None => cx,
    };
    let keys = match prop {
        Some(u) => listed(app, &format!("edit.keys.{layer}.key.{u}."), &[]),
        None => listed(app, &format!("edit.keys.{layer}.summary."), &[]),
    };
    ok(json!({
        "x": x, "y": cy, "id": row, "uid": prop,
        "toggle": format!("edit.keys.{layer}.toggle"),
        "props": listed(app, &format!("edit.keys.{layer}.prop."), &[".toggleKey"]),
        "keys": keys,
    }))
}

/// `ui.inspector.reveal {clip, prop | path}`: shows the Inspector page that draws the property
/// (Effect Controls for effects, masks, shapes, text options and animators and camera options;
/// Properties for the rest), selecting the clip and opening the groups around the property, and
/// replies with the point and id of its row once it is drawn, the page, its uid and value, and
/// the id of its stopwatch (a setting without keys) or of its ◆ (`addKey`, an animated one).
pub(super) fn inspector_reveal(app: &mut EffectcraftApp, ctx: &egui::Context, p: &Value) -> Outcome {
    let layer = match clip_param(app, p) {
        Ok(l) => l,
        Err(e) => return err(e),
    };
    let (uid, info) = match prop_param(app, layer, p) {
        Ok(Some(v)) => v,
        Ok(None) => return err("need `prop` (a uid) or `path` (e.g. transform/position)"),
        Err(e) => return err(e),
    };
    let rows = [format!("effectControls.row.{uid}"), format!("properties.prop.{uid}.label"), format!("effectControls.prop.{uid}.name")];
    let found = rows.iter().find_map(|id| find(app, id)).map(|e| (e.id.clone(), centre(e)));
    let selected = app.session.state.selected_layers.contains(&LayerId(layer));
    match found {
        Some((id, (x, y))) if selected => {
            let page = id.split('.').next().unwrap_or_default().to_string();
            // A setting without keys has its stopwatch; an animated one its ◆ (add or remove a
            // key at the playhead) between ◀ and ▶.
            let drawn = |what: &str| Some(format!("{page}.prop.{uid}.{what}")).filter(|id| find(app, id).is_some());
            ok(json!({
                "x": x, "y": y, "id": id, "page": page, "uid": uid,
                "stopwatch": drawn("stopwatch"), "addKey": drawn("keyKey"),
                "value": info.get("value").cloned().unwrap_or(Value::Null),
            }))
        }
        _ => {
            crate::panels::effect_controls::reveal_prop(app, ctx, layer, uid, true);
            Outcome::Retry(format!("the Inspector hasn't drawn the row of @{uid} yet"))
        }
    }
}

/// `ui.curves.show {tab?, clip?, prop? | path?}`: Curves on its `graph` (default) or `ease` tab.
/// With a clip, it is selected first (and with a property, that property alone, so the graph
/// shows only its curves). Replies once the tab is drawn (on the Graph tab with a property, once
/// its keys are), with the tab and the graph's drawn keys (`curves.graph.key.<uid>.<dim>.<n>`).
pub(super) fn curves_show(app: &mut EffectcraftApp, p: &Value) -> Outcome {
    let tab = match p.get("tab").and_then(Value::as_str).unwrap_or("graph") {
        "graph" => CurvesTab::Graph,
        "ease" => CurvesTab::Ease,
        other => return err(format!("unknown tab `{other}` (graph, ease)")),
    };
    let name = if tab == CurvesTab::Graph { "graph" } else { "ease" };
    let has_clip = p.get("clip").or_else(|| p.get("layer")).is_some_and(|v| !v.is_null());
    let mut want = None;
    if has_clip {
        let layer = match clip_param(app, p) {
            Ok(l) => l,
            Err(e) => return err(e),
        };
        let prop = match prop_param(app, layer, p) {
            Ok(v) => v.map(|(uid, _)| uid),
            Err(e) => return err(e),
        };
        let st = &app.session.state;
        let selected = match prop {
            Some(u) => st.selected_layers.contains(&LayerId(layer)) && st.selected_props.contains(&(LayerId(layer), u)),
            None => st.selected_layers.contains(&LayerId(layer)),
        };
        if !selected {
            if let Err(e) = app.session.execute("layer.select", json!({"layers": [layer]})) {
                return err(e);
            }
            if let Some(u) = prop
                && let Err(e) = app.session.execute("prop.select", json!({"layer": layer, "prop": u}))
            {
                return err(e);
            }
        }
        want = prop;
    }
    let drawn = app.ui.curves.tab == tab && find(app, &format!("curves.tab.{name}")).is_some();
    if !drawn {
        crate::panels::curves::open_on(app, tab);
        return Outcome::Retry("Curves isn't on screen yet".into());
    }
    let keys = match want {
        Some(u) => listed(app, &format!("curves.graph.key.{u}."), &[]),
        None => listed(app, "curves.graph.key.", &[]),
    };
    if tab == CurvesTab::Graph && want.is_some() && keys.is_empty() {
        return Outcome::Retry("Curves hasn't drawn the setting's keys yet".into());
    }
    ok(json!({"tab": name, "graph": "curves.graph", "keys": keys}))
}

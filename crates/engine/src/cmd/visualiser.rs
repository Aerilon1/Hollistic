//! `effect.fitToFrame` (an audio visualiser's header menu ▸ Fit to Frame Width):
//! Audio Spectrum, Audio Waveform or Smooth Spectrum's Start / End Points go to the frame's left
//! and right edges at the line's height, kept on the layer, in one undo step (a resized
//! sequence or a 1:1 copy needs one click, not four typed numbers). The geometry is
//! `effectcraft_render::visualiser::frame_edges` and `effectcraft_effects::visualiser::fit_points`;
//! this file holds the spec, the parsing and the edit.

use effectcraft_effects::visualiser::{WITH_SOURCE, fit_points};
use effectcraft_project::{PropGroup, Uid, Value as KV};
use serde_json::{Value, json};

use super::{CommandSpec, bad, has_layers, layer_mut, layer_p};
use crate::{EngineError, Result, Session, cmd};

const FIT: &str = "effect.fitToFrame";

/// The visualiser `effect` names (uid, 1-based index, instance name or effect id), else the
/// selected effect on the layer, else its first visualiser.
fn visualiser<'a>(fx: &'a PropGroup, p: &Value, selected: Option<Uid>) -> Option<&'a PropGroup> {
    let is_vis = |g: &&PropGroup| WITH_SOURCE.contains(&g.match_id.as_str());
    match p.get("effect") {
        Some(Value::Number(n)) => {
            let n = n.as_u64().unwrap_or(0);
            fx.groups().find(|g| g.uid == n).or_else(|| usize::try_from(n.saturating_sub(1)).ok().and_then(|i| fx.groups().nth(i)))
        }
        Some(Value::String(name)) => fx.groups().find(|g| &g.name == name || g.match_id == *name),
        _ => selected.and_then(|u| fx.groups().find(|g| g.uid == u)).filter(is_vis).or_else(|| fx.groups().find(is_vis)),
    }
}

/// `effect.fitToFrame {layer?, effect?}` → `{layer, effect, startPoint, endPoint}`.
fn fit(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, FIT)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let fx = layer.effects().ok_or_else(|| bad(FIT, "this layer has no effects"))?;
    let selected = s.state.selected_props.iter().find_map(|(l, u)| (*l == lid).then_some(*u));
    let g = visualiser(fx, p, selected).ok_or_else(|| bad(FIT, "no such effect"))?;
    if !WITH_SOURCE.contains(&g.match_id.as_str()) {
        return Err(bad(FIT, "Fit to Frame Width fits Audio Spectrum, Audio Waveform and Smooth Spectrum"));
    }
    let time = s.time_of(cid);
    let lt = layer.layer_time(time);
    let point = |id: &str| g.prop(id).map(|pr| pr.value_at(lt).as_vec2()).ok_or_else(|| bad(FIT, format!("the effect has no `{id}`")));
    let (start, end) = (point("startPoint")?, point("endPoint")?);
    let ctx = effectcraft_render::EvalCtx {
        project: &s.project,
        comp_id: cid,
        comp,
        time,
        expr: s.expr.as_deref(),
        footage: None,
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    let width = ctx.effect_bounds(layer).0[0];
    let frame = effectcraft_render::visualiser::frame_edges(&ctx, layer, (start[1] + end[1]) * 0.5);
    let (a, b) = fit_points(start, end, width, frame);
    let uid = g.uid;
    s.edit("Fit to Frame Width", None, |proj, _| {
        let g = layer_mut(proj, cid, lid)?.props.find_group_mut(uid).ok_or_else(|| bad(FIT, "the effect is gone"))?;
        for (id, v) in [("startPoint", a), ("endPoint", b)] {
            if let Some(pr) = g.prop_mut(id) {
                pr.set_value_at(lt, KV::Vec2(v));
            }
        }
        Ok(())
    })?;
    Ok(json!({"layer": lid.0, "effect": uid, "startPoint": a, "endPoint": b}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "effect.fitToFrame",
        "Fit to Frame Width",
        [],
        None,
        "{layer?, effect?: index|uid|name (default: the selected or first audio visualiser)} → {layer, effect, startPoint, endPoint} — Audio Spectrum / Audio Waveform / Smooth Spectrum's line from the frame's left to its right edge at its height, kept on the layer",
        has_layers,
        fit
    )]
}

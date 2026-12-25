//! File ▸ Interpret Footage ▸ AI Processing (`footage.setAiProcessing`): the chain
//! of restoration and upscaling models a footage item's frames go through
//! ([`effectcraft_project::Footage::ai`], run by the renderer's
//! [`effectcraft_render::ai::FrameProcessor`]).
//!
//! Only the item's chain changes: its declared size stays the file's (an upscaled frame covers
//! the same layer area at more pixels), so no layer is rescaled. One undo step; with `merge`
//! (the dialog's Preview) repeated changes fold into one.
//!

use effectcraft_comp_tools::ai::{is_upscaler, upscaler_list}; // And Classic (no AI)
use effectcraft_project::{FootageKind, FrameProcess, ItemId, ItemKind, Project};
use serde_json::{Value, json};

use super::{CommandSpec, bad, merge_p};
use crate::{Result, Session, cmd};

const CMD: &str = "footage.setAiProcessing";

/// The largest frame side the processor makes (the ML worker's limit).
pub const MAX_SIDE: u32 = 16_384;

/// Footage with pixels a chain can run on (video, image sequences, stills; not audio, data or
/// 3D models).
fn is_processable(p: &Project, i: ItemId) -> bool {
    matches!(p.item(i).map(|x| &x.kind), Some(ItemKind::Footage(f)) if f.has_video && matches!(f.kind, FootageKind::Video | FootageKind::Sequence | FootageKind::Still))
}

/// The items: `item` / `items`, else the Project panel's selection, else the selected layers'
/// footage; only processable ones.
pub fn target_items(s: &Session, p: &Value) -> Vec<ItemId> {
    let explicit: Vec<ItemId> = match p.get("items").or(p.get("item")) {
        Some(Value::Array(a)) => a.iter().filter_map(Value::as_u64).map(ItemId).collect(),
        Some(Value::Number(n)) => n.as_u64().map(ItemId).into_iter().collect(),
        _ => vec![],
    };
    let mut v = if !explicit.is_empty() {
        explicit
    } else {
        let mut sel: Vec<ItemId> = s.state.project_selection.clone();
        if !sel.iter().any(|i| is_processable(&s.project, *i))
            && let Some(c) = s.active_comp()
        {
            sel = s.state.selected_layers.iter().filter_map(|l| c.layer(*l)).filter_map(|l| l.source.item()).collect();
        }
        sel
    };
    v.retain(|i| is_processable(&s.project, *i));
    let mut seen = std::collections::HashSet::new();
    v.retain(|i| seen.insert(*i));
    v
}

fn has_footage(s: &Session) -> std::result::Result<(), String> {
    if target_items(s, &Value::Null).is_empty() { Err("select footage (or a layer of it)".into()) } else { Ok(()) }
}

/// A restoration method or setting name: `[a-z0-9._-]`, 1–64 characters.
fn is_name(m: &str) -> bool {
    !m.is_empty() && m.len() <= 64 && m.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"._-".contains(&b))
}

/// The chain from the parameters, checked: known upscaling models, factor 2 or 4, at most one
/// upscaling step, restoration methods by name with finite settings.
pub fn parse_chain(p: &Value) -> Result<Vec<FrameProcess>> {
    let raw = p.get("chain").cloned().ok_or_else(|| bad(CMD, "chain: a list of steps ([] clears it)"))?;
    let chain: Vec<FrameProcess> = serde_json::from_value(raw).map_err(|e| {
        bad(CMD, format!("chain: {e} (steps are {{\"kind\": \"upscale\", \"model\": \"compact\", \"factor\": 2}}, {{\"kind\": \"restore\", \"method\": …, \"params\"?: {{…}}}})"))
    })?;
    let mut upscales = 0;
    for step in &chain {
        match step {
            // Hollistic: the depth step went with the depth maps.
            FrameProcess::Depth { .. } => return Err(bad(CMD, "the depth step is gone: Hollistic has no depth maps")),
            FrameProcess::Upscale { model, factor } => {
                upscales += 1;
                if !is_upscaler(model) {
                    return Err(bad(CMD, format!("unknown upscaling model \"{model}\" (known: {})", upscaler_list())));
                }
                if !(*factor == 2 || *factor == 4) {
                    return Err(bad(CMD, format!("factor must be 2 or 4, not {factor}")));
                }
            }
            FrameProcess::Restore { method, params } => {
                if !is_name(method) {
                    return Err(bad(CMD, format!("restoration method \"{method}\": use a name of letters, digits, '.', '_' or '-'")));
                }
                if let Some((k, v)) = params.iter().find(|(k, v)| !is_name(k) || !v.is_finite()) {
                    return Err(bad(CMD, format!("restoration setting {k} = {v}")));
                }
            }
        }
    }
    if upscales > 1 {
        return Err(bad(CMD, "one upscaling step at most (4× is one step)"));
    }
    Ok(chain)
}

fn set_ai_processing(s: &mut Session, p: &Value) -> Result<Value> {
    let asked = parse_chain(p)?;
    let asked_upscale = asked.iter().any(|st| matches!(st, FrameProcess::Upscale { .. }));
    let chain: Vec<FrameProcess> = asked.into_iter().filter(|st| !matches!(st, FrameProcess::Upscale { .. })).collect();
    let items = target_items(s, p);
    if items.is_empty() {
        return Err(bad(CMD, "select footage with pixels (or a layer of it), or name it: item"));
    }
    if asked_upscale && chain.is_empty() {
        let stored = items.first().and_then(|i| match s.project.item(*i).map(|x| &x.kind) {
            Some(ItemKind::Footage(f)) => serde_json::to_value(&f.ai).ok(),
            _ => None,
        });
        return Ok(json!({
            "items": items.iter().map(|i| i.0).collect::<Vec<_>>(),
            "changed": 0,
            "chain": stored.unwrap_or_else(|| json!([])),
            "deprecated": true,
            "instead": ["effect.apply ec.ai.upscale"],
        }));
    }
    let factor: u32 = chain.iter().map(FrameProcess::factor).product();
    for i in &items {
        if let Some(ItemKind::Footage(f)) = s.project.item(*i).map(|x| &x.kind)
            && f.width.max(f.height).saturating_mul(factor) > MAX_SIDE
        {
            return Err(bad(CMD, format!("{}×{} upscaled {factor}× is larger than {MAX_SIDE} pixels a side", f.width, f.height)));
        }
    }
    let label = if chain.is_empty() { "Clear AI Processing" } else { "AI Processing" };
    let merge = merge_p(p).map(str::to_string);
    let changed = s.edit(label, merge.as_deref(), |proj, _| {
        let mut n = 0;
        for i in &items {
            if let Some(ItemKind::Footage(f)) = proj.item_mut(*i).map(|x| &mut x.kind)
                && f.ai != chain
            {
                f.ai = chain.clone();
                n += 1;
            }
        }
        Ok(n)
    })?;
    let mut v = json!({"items": items.iter().map(|i| i.0).collect::<Vec<_>>(), "changed": changed, "chain": serde_json::to_value(&chain).unwrap_or_default()});
    if asked_upscale {
        v["deprecated"] = json!(true);
        v["instead"] = json!(["effect.apply ec.ai.upscale"]);
    }
    Ok(v)
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "footage.setAiProcessing",
        "AI Processing...",
        ["File", "Clip Properties"],
        None,
        "{item? | items?, chain: [{kind: upscale, model, factor: 2|4} | {kind: restore, method, params?}] ([] clears), merge?} — Restore still applies. An upscale step is deprecated: use effect.apply {effect: ec.ai.upscale}. Upscale steps are dropped and no effect is added; an upscale-only call changes nothing.",
        has_footage,
        set_ai_processing
    )]
}

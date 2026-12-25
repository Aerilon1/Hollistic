//! `comp.scaleLayers` (resize a composition and scale everything in it with it, like
//! After Effects' "Scale Composition" script; upstream's narrower `comp.scale` keeps that id) and
//! `comp.upscale` (Composition ▸ Upscale Composition to 4K…: `comp.scaleLayers` plus Interpret Footage ▸ AI Processing ▸ Upscale on the
//! footage it shows, in one undo step). the maths ([`scale_comp`], the module docs
//! of `effectcraft_comp_tools::scale`) lives in `effectcraft-comp-tools`; this module keeps the
//! specs, the parameter parsers and the `Session` code.

// The maths lives in `effectcraft-comp-tools`; these names stay where callers expect them.
pub use effectcraft_comp_tools::scale::{Fit, PIXEL_SIZES, ScaleError, Scaled, ai_factor_for, factor_for, footage_in};
// Classic (no AI) is an upscaler too.
use effectcraft_comp_tools::ai::{is_upscaler, resolved_model, upscaler_list};
use effectcraft_project::comp_ai::AUTO_MODEL;
use effectcraft_project::{ItemId, Project};
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, str_p};
use crate::{EngineError, Result, Session, cmd};

/// The size from the parameters: `width` / `height` (one of them: the other keeps the aspect),
/// or `factor`.
fn target(p: &Value, old: (u32, u32), cmd: &str, default: Option<(u32, u32)>) -> Result<(u32, u32)> {
    let w = p.get("width").and_then(Value::as_u64).map(|v| v as u32);
    let h = p.get("height").and_then(Value::as_u64).map(|v| v as u32);
    let aspect = old.1.max(1) as f64 / old.0.max(1) as f64;
    match (w, h, f_p(p, "factor")) {
        (Some(w), Some(h), _) => Ok((w, h)),
        (Some(w), None, _) => Ok((w, ((w as f64 * aspect).round() as u32).max(1))),
        (None, Some(h), _) => Ok((((h as f64 / aspect).round() as u32).max(1), h)),
        (None, None, Some(f)) if f.is_finite() && f > 0.0 => Ok((((old.0 as f64 * f).round() as u32).max(1), ((old.1 as f64 * f).round() as u32).max(1))),
        (None, None, Some(_)) => Err(bad(cmd, "factor: a number above 0")),
        (None, None, None) => default.ok_or_else(|| bad(cmd, "width/height or factor")),
    }
}

fn fit_p(p: &Value, cmd: &str) -> Result<Fit> {
    match str_p(p, "fit").map(str::to_ascii_lowercase).as_deref() {
        None | Some("contain") => Ok(Fit::Contain),
        Some("cover") => Ok(Fit::Cover),
        Some(_) => Err(bad(cmd, "fit: contain|cover")),
    }
}

fn result_json(p: &Project, r: &Scaled) -> Value {
    let comps: Vec<Value> = r
        .comps
        .iter()
        .filter_map(|id| p.comp(*id).map(|c| json!({"comp": id.0, "name": p.item(*id).map(|i| i.name.clone()), "width": c.width, "height": c.height})))
        .collect();
    json!({"factor": r.factor, "width": r.width, "height": r.height, "comps": comps, "skipped": r.skipped.iter().map(|i| i.0).collect::<Vec<_>>(), "warnings": r.warnings})
}

fn scale(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "comp.scaleLayers";
    let cid = comp_id(s, p)?;
    let c = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let size = target(p, (c.width, c.height), CMD, None)?;
    let fit = fit_p(p, CMD)?;
    let recursive = b_p(p, "recursive").unwrap_or(false);
    let r = s.edit("Scale Composition", None, |proj, _| scale_comp(proj, cid, size, fit, recursive))?;
    Ok(result_json(&s.project, &r))
}

/// Resize comp `cid` to `size` and scale its contents (see `effectcraft_comp_tools::scale`). Changes
/// `p` only; the caller makes it one undo step.
pub fn scale_comp(p: &mut Project, cid: ItemId, size: (u32, u32), fit: Fit, recursive: bool) -> Result<Scaled> {
    effectcraft_comp_tools::scale::scale_comp(p, cid, size, fit, recursive).map_err(|e| match e {
        ScaleError::NoComp => EngineError::NoComp,
        ScaleError::NoFactor => bad("comp.scaleLayers", "the new size gives no scale factor"),
    })
}

// ---------------------------------------------------------------- Upscale Composition to 4K

fn upscale(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "comp.upscale";
    let cid = comp_id(s, p)?;
    let c = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let size = target(p, (c.width, c.height), CMD, Some((3840, 2160)))?;
    let fit = fit_p(p, CMD)?;
    let recursive = b_p(p, "recursive").unwrap_or(true);
    let ai = b_p(p, "ai").unwrap_or(true);
    // Without `model`: the installed default upscaler, else Classic (never one that is not installed).
    let model = str_p(p, "model").map_or_else(|| resolved_model(AUTO_MODEL), str::to_string);
    if ai && !is_upscaler(&model) {
        return Err(bad(CMD, format!("unknown upscaling model \"{model}\" (known: {})", upscaler_list())));
    }
    let ai_factor = match p.get("aiFactor").and_then(Value::as_u64) {
        Some(f @ (2 | 4)) => Some(f as u8),
        Some(_) => return Err(bad(CMD, "aiFactor: 2|4")),
        None => None,
    };
    let (r, items, over) = s.edit("Upscale Timeline", None, |proj, _| {
        let r = scale_comp(proj, cid, size, fit, recursive)?;
        let mut items = vec![];
        let mut over = vec![];
        if ai {
            let factor = ai_factor.unwrap_or_else(|| ai_factor_for(r.factor));
            let scale_index = if factor >= 4 { 1 } else { 0 };
            let (added, large) = add_leading_upscale(proj, &r.comps, &model, scale_index, Some(factor));
            items = added;
            over = large;
        }
        Ok((r, items, over))
    })?;
    let mut v = result_json(&s.project, &r);
    v["footage"] = json!(items);
    if !over.is_empty() {
        v["tooLarge"] = json!(over);
    }
    v["deprecated"] = json!(true);
    v["instead"] = if ai { json!(["comp.scaleLayers", "effect.apply ec.ai.upscale"]) } else { json!(["comp.scaleLayers"]) };
    Ok(v)
}

/// Put one Keep-size `ec.ai.upscale` at the start of each upscalable footage layer in `comps`
/// that does not already have one. `scale_index` is the Scale popup (0 is 2×, 1 is 4×, 2 is Auto).
/// `side_factor` skips a source whose upscaled side would pass [`super::ai_process::MAX_SIDE`].
pub(crate) fn add_leading_upscale(proj: &mut Project, comps: &[ItemId], model: &str, scale_index: u32, side_factor: Option<u8>) -> (Vec<u64>, Vec<u64>) {
    use effectcraft_effects::ai_upscale;
    use effectcraft_project::build::Ids;
    use effectcraft_project::{GroupKind, ItemKind, LayerId, LayerSource};
    let Some(spec) = effectcraft_effects::find(ai_upscale::ID) else { return (vec![], vec![]) };
    let model_i = ai_upscale::popup_index_of(model);
    let mut added = vec![];
    let mut over = vec![];
    let mut seen = std::collections::HashSet::new();
    let targets: Vec<(ItemId, LayerId, ItemId, [f64; 2], u32)> = comps
        .iter()
        .filter_map(|cid| proj.comp(*cid).map(|c| (*cid, c)))
        .flat_map(|(cid, c)| {
            c.layers
                .iter()
                .filter_map(|l| {
                    if l.switches.adjustment {
                        return None;
                    }
                    let LayerSource::Footage { item } = l.source else { return None };
                    let side = match proj.item(item).map(|it| &it.kind) {
                        Some(ItemKind::Footage(f))
                            if f.has_video
                                && matches!(
                                    f.kind,
                                    effectcraft_project::FootageKind::Video
                                        | effectcraft_project::FootageKind::Sequence
                                        | effectcraft_project::FootageKind::Still
                                )
                                && !effectcraft_render::is_vector_footage(f)
                                && f.depth_bake.is_none() =>
                        {
                            f.width.max(f.height)
                        }
                        _ => return None,
                    };
                    let size = match proj.item(item).map(|it| &it.kind) {
                        Some(ItemKind::Footage(f)) => [f64::from(f.width), f64::from(f.height)],
                        _ => [f64::from(c.width), f64::from(c.height)],
                    };
                    Some((cid, l.id, item, size, side))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    for (cid, lid, item, size, side) in targets {
        if side_factor.is_some_and(|f| side.saturating_mul(u32::from(f)) > super::ai_process::MAX_SIDE) {
            if seen.insert(item) {
                over.push(item.0);
            }
            continue;
        }
        let mut next = proj.next_id;
        let Ok(layer) = crate::commands::layer_mut(proj, cid, lid) else { continue };
        let already = layer.effects().is_some_and(|fx| fx.groups().any(|g| matches!(&g.kind, GroupKind::Effect { effect } if effect == ai_upscale::ID)));
        if already {
            continue;
        }
        let Some(fx) = layer.props.sub_mut("effects") else { continue };
        fx.children.insert(0, effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, size).into());
        if let Some(effectcraft_project::Node::Group(g)) = fx.children.first_mut() {
            set_enum(g, "model", model_i);
            set_enum(g, "scale", scale_index);
            set_enum(g, "placement", ai_upscale::PLACEMENT_KEEP);
        }
        proj.next_id = next;
        if seen.insert(item) {
            added.push(item.0);
        }
    }
    (added, over)
}

fn set_enum(g: &mut effectcraft_project::PropGroup, id: &str, v: u32) {
    use effectcraft_keyframe::Value as KV;
    if let Some(prop) = g.prop_mut(id) {
        prop.value = KV::Enum(v);
        prop.keys.clear();
        prop.expr = None;
    }
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![
        // Upstream added its own `comp.scale` (one of factor / width / height, refuses two):
        // this wider one (both sides, fit, recursive) is `comp.scaleLayers`.
        cmd!(
            "comp.scaleLayers",
            "Scale Composition to Size",
            [],
            None,
            "{comp?, width?, height? (one of them keeps the aspect) | factor?, fit?: contain|cover (another aspect: one uniform factor, centred), recursive?: bool (scale the precomps it shows too)}",
            has_comp,
            scale
        ),
        cmd!(
            "comp.upscale",
            "Upscale Timeline to 4K...",
            [],
            None,
            "{comp?, width?, height? (default 3840×2160) | factor?, fit?: contain|cover, recursive?: bool (default true), ai?: bool, model?: an upscaler id or classic, aiFactor?: 2|4} — Deprecated. Use comp.scaleLayers, then effect.apply {effect: ec.ai.upscale} (placement 0 keeps size). Still resizes; when ai is true (default) it also inserts one leading Keep-size ec.ai.upscale on each footage layer that does not already have one.",
            has_comp,
            upscale
        ),
    ]
}

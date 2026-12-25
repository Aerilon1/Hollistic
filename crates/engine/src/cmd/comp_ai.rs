//! Composition Settings ▸ AI: the comp's
//! Fill frames and Upscale options (`effectcraft_project::comp_ai`), set by `comp.aiOptions` or
//! by the `ai` object of `comp.new` / `comp.settings` (so the dialog's OK stays one undo step).
//!
//! - `upscale: uhd` (Whole composition to 4K UHD) runs `comp.upscale` to 3840 × 2160, inserts one
//!   leading Keep-size AI Upscale on footage layers, and stores the flag off, in one undo step.
//! - `upscale: render` (At render) stores the flag off and does not stamp the queue. Render
//!   Settings carries the export upscale.
//! - `fillQuality: good` (eligible layers show Flow Retime's Cel Synth in-betweens
//!   (an implicit instance, `effectcraft_render::comp_ai::fill_good`); `best`: the
//!   same at Quality ▸ Best.

// The patch, model resolution and At-render default live in `effectcraft-comp-tools`.
pub use effectcraft_comp_tools::ai::has_options;
pub(crate) use effectcraft_comp_tools::ai::{AiPatch, resolved_model};
use effectcraft_comp_tools::ai::{UHD, model_of, render_upscale};
use effectcraft_comp_tools::ai::{is_upscaler, upscaler_list}; // And Classic (no AI)
use effectcraft_project::comp_ai::{AUTO_MODEL, Fill, FillQuality, Upscale};
use effectcraft_project::render_queue::RenderSettings;
use effectcraft_project::{Comp, ItemId, Project};
use serde_json::{Value, json};

use super::{CommandSpec, bad, comp_id, has_comp};
use crate::{EngineError, Result, Session, cmd};

const CMD: &str = "comp.aiOptions";
const LABEL: &str = "Composition AI Options";

/// `{fill?, fillQuality?, upscale?, upscaleModel?}` of `cmd`.
fn parse_patch(v: &Value, cmd: &str) -> Result<AiPatch> {
    let text = |k: &str| -> Result<Option<&str>> {
        match v.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(x)) => Ok(Some(x.as_str())),
            Some(_) => Err(bad(cmd, format!("{k}: a string"))),
        }
    };
    let fill = match text("fill")? {
        None => None,
        Some(x) => Some(Fill::parse(x).ok_or_else(|| bad(cmd, "fill: off|auto"))?),
    };
    let fill_quality = match text("fillQuality")? {
        None => None,
        // Best accepted.
        Some(x) => Some(FillQuality::parse(x).ok_or_else(|| bad(cmd, "fillQuality: neural|good|best"))?),
    };
    let upscale = match text("upscale")? {
        None => None,
        Some(x) => Some(Upscale::parse(x).ok_or_else(|| bad(cmd, "upscale: off|auto|uhd|render"))?),
    };
    let model = match text("upscaleModel")? {
        None => None,
        Some(x) if x.eq_ignore_ascii_case(AUTO_MODEL) => Some(AUTO_MODEL.to_string()),
        Some(x) if is_upscaler(x) => Some(x.to_string()),
        Some(_) => return Err(bad(cmd, format!("upscaleModel: auto or a model ({})", upscaler_list()))),
    };
    Ok(AiPatch { fill, fill_quality, upscale, model })
}

/// The `ai` object of `comp.new` / `comp.settings` (`None`: absent or null).
fn patch_of(p: &Value, cmd: &str) -> Result<Option<AiPatch>> {
    match p.get("ai") {
        None | Some(Value::Null) => Ok(None),
        Some(v @ Value::Object(_)) => parse_patch(v, cmd).map(Some),
        Some(_) => Err(bad(cmd, "ai: {fill?, fillQuality?, upscale?, upscaleModel?}")),
    }
}

/// `comp.new` / `comp.settings`: their `ai` object (if any) set on `c` (one line in each, inside
/// their edit).
pub(crate) fn apply_param(c: &mut Comp, p: &Value, cmd: &str) -> Result<()> {
    if let Some(a) = patch_of(p, cmd)? {
        a.apply(c);
    }
    Ok(())
}

/// Composition `cid` to 4K UHD, and one leading Keep-size AI Upscale on its footage layers
/// (`comp.upscale`). A comp that is already that size still gets the effect.
fn upscale_to_uhd(s: &mut Session, cid: ItemId, model: &str) -> Result<()> {
    s.execute("comp.upscale", json!({"comp": cid.0, "width": UHD.0, "height": UHD.1, "ai": true, "model": resolved_model(model)}))?;
    Ok(())
}

/// `comp.new` / `comp.settings` whose `ai.upscale` is `uhd`: run the command with the flag stored
/// off, then resize to 4K and insert one leading Keep-size effect, as one undo step named `label`.
/// Leaving `uhd` on the inner call would recurse (`run` calls this again). Storing Auto would
/// insert a second effect. `None`: no 4K UHD asked (the command runs as usual).
pub(crate) fn with_uhd(s: &mut Session, p: &Value, label: &str, run: fn(&mut Session, &Value) -> Result<Value>) -> Result<Option<Value>> {
    let uhd = p.get("ai").and_then(|a| a.get("upscale")).and_then(Value::as_str).is_some_and(|u| u.eq_ignore_ascii_case(Upscale::Uhd.id()));
    if !uhd {
        return Ok(None);
    }
    let mut q = p.clone();
    if let Some(ai) = q.get_mut("ai").and_then(Value::as_object_mut) {
        ai.insert("upscale".into(), json!("off"));
    }
    let mut v = super::app_more::grouped(s, label, |s| {
        let mut v = run(s, &q)?;
        let cid = match v.get("comp").and_then(Value::as_u64) {
            Some(id) => ItemId(id),
            None => comp_id(s, &q)?,
        };
        let model = s.project.comp(cid).map(model_of).unwrap_or_else(|| AUTO_MODEL.to_string());
        upscale_to_uhd(s, cid, &model)?;
        if let (Some(c), Some(o)) = (s.project.comp(cid), v.as_object_mut())
            && o.contains_key("width")
        {
            o.insert("width".into(), json!(c.width));
            o.insert("height".into(), json!(c.height));
        }
        Ok(v)
    })?;
    mark_upscale(&mut v, Some(Upscale::Uhd));
    Ok(Some(v))
}

/// `upscale: auto` on an existing comp: one leading Scale-Auto AI Upscale on each footage layer
/// that does not already have one. The flag itself is stored Off.
pub(crate) fn insert_auto(proj: &mut Project, cid: ItemId, p: &Value, cmd: &str) -> Result<()> {
    let Some(patch) = patch_of(p, cmd)? else { return Ok(()) };
    if patch.upscale != Some(Upscale::Auto) {
        return Ok(());
    }
    let model = patch.model.unwrap_or_else(|| proj.comp(cid).map(model_of).unwrap_or_else(|| AUTO_MODEL.to_string()));
    super::comp_scale::add_leading_upscale(proj, &[cid], &model, effectcraft_effects::ai_upscale::SCALE_AUTO, None);
    Ok(())
}

pub(crate) fn mark_upscale(v: &mut Value, upscale: Option<Upscale>) {
    let Some(u) = upscale else { return };
    let Some(o) = v.as_object_mut() else { return };
    o.insert("deprecated".into(), json!(true));
    let instead = match u {
        Upscale::Uhd => json!(["comp.scaleLayers", "effect.apply ec.ai.upscale"]),
        Upscale::Render => json!(["renderQueue.setRenderSettings"]),
        Upscale::Auto | Upscale::Off => json!(["effect.apply ec.ai.upscale"]),
    };
    o.insert("instead".into(), instead);
    if u == Upscale::Render {
        o.insert("warnings".into(), json!(["renderQueue.setRenderSettings"]));
    }
}

/// `renderQueue.add`: At render gives a new item of comp `cid` AI upscale output to
/// 4K UHD (factor 2 up to a 2× step from the comp's longer side, else 4), unless the parameters
/// or the template already chose, or the comp is 4K UHD or larger already.
pub(crate) fn queue_default(project: &Project, cid: ItemId, p: &Value, rs: &mut RenderSettings) {
    if p.get("aiUpscale").is_some() || rs.ai_upscale.is_some() {
        return;
    }
    let Some(c) = project.comp(cid) else { return };
    if let Some(up) = render_upscale(c) {
        rs.ai_upscale = Some(up);
    }
}

/// The comp's options as `comp.aiOptions` returns them.
fn options_json(project: &Project, cid: ItemId) -> Value {
    let a = project.comp(cid).and_then(|c| c.ai.clone()).unwrap_or_default();
    json!({
        "comp": cid.0,
        "fill": a.fill.id(),
        "fillQuality": a.fill_quality.id(),
        "upscale": a.upscale.id(),
        "upscaleModel": a.upscale_model,
        "resolvedModel": resolved_model(&a.upscale_model),
    })
}

fn store(s: &mut Session, cid: ItemId, patch: &AiPatch) -> Result<()> {
    s.edit(LABEL, None, |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        patch.apply(c);
        Ok(())
    })
}

fn ai_options(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let patch = parse_patch(p, CMD)?;
    if patch.uhd() {
        let model = match &patch.model {
            Some(m) => m.clone(),
            None => s.project.comp(cid).map(model_of).unwrap_or_else(|| AUTO_MODEL.to_string()),
        };
        super::app_more::grouped(s, LABEL, |s| {
            upscale_to_uhd(s, cid, &model)?;
            store(s, cid, &patch)
        })?;
    } else if !patch.is_empty() {
        s.edit(LABEL, None, |proj, _| {
            {
                let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
                patch.apply(c);
            }
            if patch.upscale == Some(Upscale::Auto) {
                let model = patch.model.clone().unwrap_or_else(|| proj.comp(cid).map(model_of).unwrap_or_else(|| AUTO_MODEL.to_string()));
                super::comp_scale::add_leading_upscale(proj, &[cid], &model, effectcraft_effects::ai_upscale::SCALE_AUTO, None);
            }
            Ok(())
        })?;
    }
    let mut v = options_json(&s.project, cid);
    mark_upscale(&mut v, patch.upscale.filter(|u| *u != Upscale::Off));
    Ok(v)
}

pub(crate) fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "comp.aiOptions",
        "Composition AI Options",
        [],
        None,
        "{comp?, fill?: off|auto, fillQuality?: neural|good|best, upscale?: off|auto|uhd|render, upscaleModel?} -> the options. comp.new / comp.settings take the same fields as `ai`. Fill frames still applies. upscale is deprecated: use effect.apply {effect: ec.ai.upscale}. auto inserts one leading Scale-Auto effect and stores the flag off. uhd resizes to 3840x2160 and inserts one leading Keep-size effect (comp.scaleLayers plus the effect), one undo step, and stores the flag off. render stores the flag off and does not stamp the queue; set Render Settings with renderQueue.setRenderSettings.",
        has_comp,
        ai_options
    )]
}

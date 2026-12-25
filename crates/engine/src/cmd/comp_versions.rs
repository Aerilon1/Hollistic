//! Linked aspect-ratio versions of a composition: `comp.makeVersions`
//! (Composition ▸ Make Versions…) and `comp.versionsInfo` (what the dialog offers). Hollistic:
//! Queue All Versions (`renderQueue.addVersions`) is gone; each version exports on its own. The versions follow the master
//! (it is nested in each, collapsed), keep their own place for the layers given a role (Essential
//! Properties of the nesting layer) and hold linked, re-aimed copies of its cameras and lights. The
//! project logic is `effectcraft_comp_tools::versions`; this file holds the specs, the parsing and
//! the session code. The aspects and names are those of `sequence.makeVersion`.

use effectcraft_comp_tools::versions::{self as cv, Role, VersionSpec};
use effectcraft_effects::autoreframe as fx;
use effectcraft_project::{ItemId, LayerId};
use serde_json::{Value, json};

use super::edit_tracks::vertical_version::VERSIONS;
use super::{CommandSpec, bad, comp_id, has_comp, resolve_layer};
use crate::{EngineError, Result, Session, cmd, query};

const MAKE: &str = "comp.makeVersions";

/// The aspect label of a frame size (the nearest of Auto Reframe's).
fn aspect_of(w: u32, h: u32) -> &'static str {
    fx::ASPECTS.get(fx::aspect_index(w as f64, h as f64) as usize).copied().unwrap_or("")
}

/// The frame size of an `aspect` version of a `w`×`h` master (its short side kept, even sizes).
fn size_for(w: u32, h: u32, aspect: &str) -> (u32, u32) {
    let i = fx::ASPECTS.iter().position(|a| *a == aspect).unwrap_or(0) as u32;
    super::reframe::sequence_size_for(w, h, fx::aspect_ratio(i))
}

/// `layers: [{layer, role}]`, or the default roles.
fn roles_p(s: &Session, cid: ItemId, p: &Value) -> Result<Vec<(LayerId, Role)>> {
    let Some(list) = p.get("layers").filter(|v| !v.is_null()) else { return Ok(cv::default_roles(&s.project, cid)) };
    let list = list.as_array().ok_or_else(|| bad(MAKE, "`layers` is a list of {layer, role: fit|fill|shared}"))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let mut out = vec![];
    for e in list {
        let lv = e.get("layer").ok_or_else(|| bad(MAKE, "each `layers` entry needs `layer`"))?;
        let lid = resolve_layer(comp, lv).ok_or_else(|| bad(MAKE, format!("no layer {lv}")))?;
        let role = e.get("role").and_then(Value::as_str).unwrap_or("fit");
        let role = Role::parse(role).ok_or_else(|| bad(MAKE, format!("role: fit|fill|shared, not `{role}`")))?;
        out.push((lid, role));
    }
    Ok(out)
}

fn make_versions(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    // Every comp is a sequence; any of them can have versions.
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (w, h) = (comp.width, comp.height);
    let own = aspect_of(w, h);
    let existing: Vec<&'static str> =
        cv::versions_of(&s.project, cid).into_iter().filter_map(|v| s.project.comp(v).map(|c| aspect_of(c.width, c.height))).collect();
    let asked: Vec<String> = match p.get("ratios").filter(|v| !v.is_null()) {
        Some(Value::Array(a)) => {
            a.iter().map(|v| v.as_str().map(str::to_string).ok_or_else(|| bad(MAKE, "`ratios` is a list of 9:16 | 1:1 | 4:5"))).collect::<Result<_>>()?
        }
        Some(_) => return Err(bad(MAKE, "`ratios` is a list of 9:16 | 1:1 | 4:5")),
        None => VERSIONS.iter().map(|(a, _)| a.to_string()).filter(|a| a != own).collect(),
    };
    let base = s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let mut specs = vec![];
    let mut skipped = vec![];
    for a in &asked {
        let (aspect, suffix) = *VERSIONS.iter().find(|(x, _)| x == a).ok_or_else(|| bad(MAKE, format!("ratio: 9:16 | 1:1 | 4:5, not `{a}`")))?;
        if aspect == own || existing.contains(&aspect) {
            skipped.push(aspect);
            continue;
        }
        let (vw, vh) = size_for(w, h, aspect);
        let taken: Vec<String> = specs.iter().map(|v: &VersionSpec| v.name.clone()).collect();
        let name = s.project.unique_item_name(&format!("{base} {suffix}"), |_| false);
        let name = if taken.contains(&name) { format!("{name} {aspect}") } else { name };
        specs.push(VersionSpec { name, aspect: aspect.to_string(), width: vw, height: vh });
    }
    if specs.is_empty() {
        return Err(bad(MAKE, format!("nothing to make: the composition is {own} and has versions {:?}", existing)));
    }
    let roles = roles_p(s, cid, p)?;
    let made = s.edit("Make Versions", None, |proj, st| {
        let made = cv::make(proj, cid, &specs, &roles).map_err(|e| bad(MAKE, e))?;
        st.project_selection = made.comps.clone();
        Ok(made)
    })?;
    let versions: Vec<Value> =
        made.comps.iter().zip(&specs).map(|(id, v)| json!({"comp": id.0, "name": v.name, "aspect": v.aspect, "width": v.width, "height": v.height})).collect();
    Ok(json!({"versions": versions, "overrides": made.overrides.iter().map(|l| l.0).collect::<Vec<_>>(), "linked": made.linked, "skipped": skipped}))
}

fn versions_info(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let own = aspect_of(comp.width, comp.height);
    let versions: Vec<Value> = cv::versions_of(&s.project, cid)
        .into_iter()
        .filter_map(|v| {
            let c = s.project.comp(v)?;
            Some(json!({"comp": v.0, "name": s.project.item(v).map(|i| i.name.clone()), "aspect": aspect_of(c.width, c.height), "width": c.width, "height": c.height}))
        })
        .collect();
    let have: Vec<&str> = versions.iter().filter_map(|v| v["aspect"].as_str()).collect();
    let ratios: Vec<Value> = VERSIONS
        .iter()
        .map(|(a, _)| {
            let (w, h) = size_for(comp.width, comp.height, a);
            json!({"aspect": a, "width": w, "height": h, "own": *a == own, "exists": have.contains(a)})
        })
        .collect();
    let roles = cv::default_roles(&s.project, cid);
    let layers: Vec<Value> = comp
        .layers
        .iter()
        .filter(|l| l.name != cv::CONTROLS)
        .map(|l| {
            let role = roles.iter().find(|(id, _)| *id == l.id).map_or(Role::Shared, |(_, r)| *r);
            json!({"layer": l.id.0, "name": l.name, "role": role.id(), "canOverride": cv::overridable(l) && !l.switches.locked})
        })
        .collect();
    Ok(json!({
        "comp": cid.0,
        "sequence": comp.edit.is_some(),
        "aspect": own,
        "master": cv::master_of(&s.project, cid).map(|m| m.0),
        "ratios": ratios,
        "layers": layers,
        "versions": versions,
    }))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "comp.makeVersions",
            "Make Versions...",
            [],
            None,
            "{comp?, ratios?: [9:16|1:1|4:5] (default: every one the comp isn't and has no version of), layers?: [{layer, role: fit|fill|shared}] (default: text layers fit, layers covering the frame fill; given: the rest shared)}",
            has_comp,
            make_versions
        ),
        query!(
            "comp.versionsInfo",
            "Composition Versions",
            "{comp?} → {aspect, ratios, layers: [{layer, name, role, canOverride}], versions, master}",
            versions_info
        ),
    ]
}

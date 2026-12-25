//! Warp Stabilizer commands (Effect ▸ Distort ▸ Warp Stabilizer's Analyze / Cancel, the clip
//! menu's Stabilize, Clip ▸ Track & Stabilize ▸ Warp Stabilizer, the Tracker panel button) and its
//! status query.
//!
//! - `track.warpStabilizer`: apply and analyse in one click. Unlike Effects ▸ Warp Stabilizer
//!   (After Effects' defaults: Subspace Warp), it sets **Position, Scale, Rotation** with
//!   **Preserve Scale** on: rigid, never bends the picture, and doesn't pulse in and out when
//!   the camera moves towards the subject (a chest-mounted camera breathing). `method` /
//!   `preserveScale` override that.
//! - `warp.analyze`, `warp.cancel`.
//! - `warp.status`: the analysis state, the plan at the current time and, with `curves: true`,
//!   the solved per-frame correction as curves plus summary numbers ([`curves`]).

use effectcraft_project::{GroupKind, ItemId, Layer, LayerId, PropGroup, Uid};
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, has_comp, layer_p};
use crate::offload::{JobKind, WorkerJob};
use crate::{EngineError, Result, Session, cmd, query};

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "track.warpStabilizer",
            "Warp Stabilizer",
            ["Clip", "Track & Stabilize"],
            None,
            "{layer?, wait?, method?: 0-3|Position|Position, Scale, Rotation|Perspective|Subspace Warp (default Position, Scale, Rotation), preserveScale?: bool (default true)}",
            can_stabilize,
            warp_apply
        ),
        cmd!("warp.analyze", "Analyze", [], None, "{layer?, effect?: uid|name|index, wait?: block until done}", has_comp, warp_analyze),
        cmd!("warp.cancel", "Cancel", [], None, "{}", is_analyzing, |s, _| Ok(json!({"stopped": s.stop_warp()}))),
        query!(
            "warp.status",
            "Warp Stabilizer Status",
            "{layer?, effect?, curves?: bool (also return the per-frame correction and the picture's path before and after as x/y/rotation/scale curves, with shake numbers: jitterPx, jitterDeg, jitterZoomPct (zoom pulsing), zoomRangePct, rotationRangeDeg)}",
            warp_status
        ),
    ]
}

// ---------------------------------------------------------------- Warp Stabilizer

fn can_stabilize(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    let c = s.active_comp().ok_or("no sequence or composition is open")?;
    match s.state.selected_layers.first().and_then(|l| c.layer(*l)) {
        Some(l) if l.has_video() && !l.switches.adjustment => Ok(()),
        Some(_) => Err("Warp Stabilizer needs a footage or composition layer".into()),
        None => Err("select a layer to stabilize".into()),
    }
}

fn is_analyzing(s: &Session) -> std::result::Result<(), String> {
    if s.is_warp_analyzing() { Ok(()) } else { Err("no Warp Stabilizer analysis is running".into()) }
}

fn is_warp(g: &PropGroup) -> bool {
    matches!(&g.kind, GroupKind::Effect { effect } if effect == effectcraft_effects::warp_stab::ID)
}

/// (comp, layer, effect uid) of a Warp Stabilizer: `layer` / `effect` (uid, name or 1-based
/// index among the layer's effects), else a selected one, else the layer's first.
fn warp_p(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, LayerId, Uid)> {
    let cid = super::comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let candidates: Vec<LayerId> = match p.get("layer") {
        Some(v) => vec![super::resolve_layer(comp, v).ok_or_else(|| bad(cmd, format!("no layer {v}")))?],
        None => {
            let mut v: Vec<LayerId> = s.state.selected_props.iter().map(|(l, _)| *l).collect();
            v.extend(s.state.selected_layers.iter().copied());
            v.extend(comp.layers.iter().map(|l| l.id));
            v
        }
    };
    for lid in candidates {
        let Some(fx) = comp.layer(lid).and_then(Layer::effects) else { continue };
        let g = match p.get("effect") {
            Some(Value::Number(n)) => {
                let n = n.as_u64().unwrap_or(0);
                fx.groups().find(|g| g.uid == n).or_else(|| fx.groups().nth((n as usize).saturating_sub(1)))
            }
            Some(Value::String(name)) => fx.groups().find(|g| &g.name == name),
            _ => s
                .state
                .selected_props
                .iter()
                .find_map(|(l, u)| (*l == lid).then(|| fx.groups().find(|g| g.uid == *u && is_warp(g))).flatten())
                .or_else(|| fx.groups().find(|g| is_warp(g))),
        };
        if let Some(g) = g.filter(|g| is_warp(g)) {
            return Ok((cid, lid, g.uid));
        }
        if p.get("layer").is_some() {
            break;
        }
    }
    Err(bad(cmd, "no Warp Stabilizer found (apply Effects ▸ Distort ▸ Warp Stabilizer first)"))
}

fn warp_analyze(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid, uid) = warp_p(s, p, "warp.analyze")?;
    let wait = b_p(p, "wait").unwrap_or(false);
    // An explicit Analyze re-tracks every frame (after installing a missing AI model).
    let n = s.start_warp_seeded(cid, lid, uid, wait, false).map_err(EngineError::Other)?;
    let mut out = s.with_analysis_warning(
        json!({"layer": lid.0, "effect": uid, "frames": n, "running": s.is_warp_analyzing(), "progress": s.warp_progress()}),
        "warp",
        Some((cid, lid, Some(uid))),
    );
    if wait {
        out["status"] = warp_status(s, &json!({"layer": lid.0, "effect": uid, "comp": cid.0}))?;
    }
    Ok(out)
}

/// The one-click Stabilize (clip menu, Clip ▸ Track & Stabilize ▸ Warp Stabilizer, the Tracker
/// panel button): apply the effect with rigid settings (see the module docs) and analyse it.
/// Applying and setting the method are one undo step.
fn warp_apply(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "track.warpStabilizer";
    let (cid, lid) = layer_p(s, p, c)?;
    let method = match p.get("method") {
        None | Some(Value::Null) => ONE_CLICK_METHOD,
        Some(Value::Number(n)) => {
            n.as_u64().filter(|n| (*n as usize) < effectcraft_effects::warp_stab::METHODS.len()).ok_or_else(|| bad(c, "method: 0 to 3"))?
        }
        Some(Value::String(m)) => effectcraft_effects::warp_stab::METHODS
            .iter()
            .position(|x| x.eq_ignore_ascii_case(m))
            .map(|i| i as u64)
            .ok_or_else(|| bad(c, format!("method: one of {}", effectcraft_effects::warp_stab::METHODS.join(" | "))))?,
        Some(v) => return Err(bad(c, format!("method: a number or a name, got {v}"))),
    };
    let preserve = b_p(p, "preserveScale").unwrap_or(true);
    let uid = super::app_more::grouped(s, "Stabilize", |s| {
        let r = s.execute("effect.apply", json!({"effect": effectcraft_effects::warp_stab::ID, "layers": [lid.0], "comp": cid.0}))?;
        let uid = r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| EngineError::Other("the effect could not be applied".into()))?;
        let path = r["paths"].get(0).and_then(Value::as_str).ok_or_else(|| EngineError::Other("the effect could not be applied".into()))?.to_string();
        s.execute("prop.set", json!({"comp": cid.0, "layer": lid.0, "path": format!("{path}/stabilization/method"), "value": method}))?;
        s.execute("prop.set", json!({"comp": cid.0, "layer": lid.0, "path": format!("{path}/stabilization/preserveScale"), "value": preserve}))?;
        Ok(uid)
    })?;
    let wait = b_p(p, "wait").unwrap_or(false);
    // An explicit Analyze re-tracks every frame (after installing a missing AI model).
    let n = s.start_warp_seeded(cid, lid, uid, wait, false).map_err(EngineError::Other)?;
    Ok(s.with_analysis_warning(
        json!({"layer": lid.0, "effect": uid, "frames": n, "running": s.is_warp_analyzing(), "progress": s.warp_progress(), "method": effectcraft_effects::warp_stab::METHODS.get(method as usize), "preserveScale": preserve}),
        "warp",
        Some((cid, lid, Some(uid))),
    ))
}

/// The one-click Stabilize's method: Position, Scale, Rotation (index in `warp_stab::METHODS`).
const ONE_CLICK_METHOD: u64 = 1;

fn warp_status(s: &mut Session, p: &Value) -> Result<Value> {
    s.poll_warp(false);
    let at = warp_p(s, p, "warp.status").ok();
    let mut out = s.with_analysis_warning(
        json!({"running": s.is_warp_analyzing(), "progress": s.warp_progress(), "banner": s.warp_progress().map(|p| p.banner())}),
        "warp",
        at.map(|(c, l, u)| (c, l, Some(u))),
    );
    let Some((cid, lid, uid)) = at else { return Ok(out) };
    // (the project's `Arc`: the borrows outlive starting a job below)
    let project = s.project.clone();
    let comp = project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = layer.props.find_group(uid).ok_or(EngineError::NoComp)?;
    let ctx = effectcraft_render::EvalCtx::new(&project, cid, comp, s.time_of(cid));
    let params = effectcraft_effects::flatten_params(g, &mut |pr| ctx.value(layer, pr));
    let analysis = effectcraft_effects::warp_stab::analysis(&params);
    out["layer"] = json!(lid.0);
    out["effect"] = json!(uid);
    out["analyzed"] = json!(analysis.is_some());
    out["pending"] = json!(s.warp_pending.contains(&(cid, lid, uid)));
    // The settings that shape the stabilization, in the Inspector's words.
    let pick = |id: &str, names: &[&str]| {
        let i = effectcraft_effects::warp_stab::param(&params, id).map_or(0, effectcraft_keyframe::Value::as_enum) as usize;
        json!(names.get(i))
    };
    out["result"] = pick("stabilization/result", &effectcraft_effects::warp_stab::RESULTS);
    out["method"] = pick("stabilization/method", &effectcraft_effects::warp_stab::METHODS);
    out["preserveScale"] =
        json!(effectcraft_effects::warp_stab::param(&params, "stabilization/preserveScale").is_some_and(effectcraft_keyframe::Value::as_bool));
    out["framing"] = pick("borders/framing", &effectcraft_effects::warp_stab::FRAMINGS);
    if let Some(a) = analysis {
        out["frames"] = json!(a.frames.len());
        out["size"] = json!(a.size);
        let lt = layer.layer_time(s.time_of(cid)).seconds();
        // Solving the plan takes seconds for a long Subspace Warp clip: where jobs run
        // elsewhere (the browser) it is never solved here but in a job worker, and the status
        // says "stabilizing" until the summary arrives (`WorkerReply::WarpPlan`).
        let plan = if s.offloads() {
            let cached = effectcraft_effects::warp_stab::cached_summary_at(&params, lt);
            if cached.is_none() {
                out["stabilizing"] = json!(true);
                if s.offloaded(JobKind::Warp).is_none() && s.offloaded(JobKind::WarpPlan).is_none() {
                    let t = s.time_of(cid);
                    if let Err(e) = s.offload_analysis(WorkerJob::WarpPlan { comp: cid, layer: lid, effect: uid, time: t }) {
                        log::warn!("warp.status: {e}");
                    }
                }
            }
            cached
        } else {
            effectcraft_effects::warp_stab::summary_at(&params, lt)
        };
        if let Some((k, plan)) = plan {
            out["frame"] = json!(k);
            out["autoScale"] = json!(plan.auto_scale * 100.0);
            out["crop"] = json!(plan.crop);
            out["validFraction"] = json!(plan.valid_fraction);
            out["warp"] = json!(plan.warps.get(k));
            if let Some(pts) = a.frames.get(k) {
                out["features"] = json!(pts.features);
                out["inliers"] = json!(pts.inliers);
            }
            if b_p(p, "curves").unwrap_or(false) {
                out["curves"] = curves(&a, &plan);
            }
        } else if b_p(p, "curves").unwrap_or(false) {
            out["curves"] = Value::Null;
        }
    }
    Ok(out)
}

/// `warp.status`'s `curves`: what the stabilization does to every frame, for agents to judge
/// shake and zoom pulsing numerically ([`effectcraft_track::stab_report`]): `correction` (the
/// transform applied per frame), `raw` / `stabilized` (the picture's path through the frame
/// before and after), `before` / `after` (shake numbers), `frameDuration` (seconds per value).
fn curves(a: &effectcraft_track::stabilize::WarpAnalysis, plan: &effectcraft_effects::warp_stab::PlanSummary) -> Value {
    let warps: Vec<effectcraft_track::Homography> = plan.warps.iter().map(|m| effectcraft_track::Homography(*m)).collect();
    let r = effectcraft_track::stab_report::report(a, &warps);
    let mut v = serde_json::to_value(&r).unwrap_or(Value::Null);
    v["frameDuration"] = json!(a.frame_duration);
    v["start"] = json!(a.start);
    v
}

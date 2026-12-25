//! Layer ▸ Time ▸ Stretch to Playhead, Add Speed Point and Reset Time: retiming a
//! clip through its Time Remap curve.
//!
//! - `layer.retimeToTime` stretches a layer so its out (or in) point lands on the playhead by
//!   rescaling its Time Remap keys (turned on first when off), so a shaped curve keeps its shape
//!   and the Graph Editor can tune it afterwards. Upstream's `layer.stretchOutToTime` /
//!   `layer.stretchInToTime` (`Cmd+Alt+,` / `Cmd+Shift+,`) are the plain Time Stretch versions.
//! - `layer.addSpeedPoint` adds a Time Remap key at the playhead without changing the curve.
//! - `layer.resetTime` puts the layer back to normal speed showing the range it showed.

use std::collections::HashMap;

use effectcraft_keyframe::Keyframe;
use effectcraft_project::{FrameBlend, GroupKind, ItemKind, Layer, LayerId, Node};
use effectcraft_retime::speed::{ensure_remap, insert_point, remappable, scale, scale_keys, shown_range};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use super::edit_clips::retime_group;
use super::edit_tracks::{edit_view, fit_retimed};
use super::{CommandSpec, b_p, bad, f_p, has_layers, layers_p, merge_p, str_p};
use crate::{EngineError, Result, Session, cmd};

/// The Flow Retime effect: Reset Time removes it unless `keepFlowRetime`.
const FLOW_RETIME: &str = "ec.time.flowRetime";

/// Each layer's source duration (stills have none), as `layer.enableTimeRemap` reads it.
fn source_ends(s: &Session, layers: &[&Layer]) -> HashMap<LayerId, Tick> {
    layers.iter().filter_map(|l| Some((l.id, l.source.item().and_then(|i| s.project.item(i))?.duration()?))).collect()
}

// ---------------------------------------------------------------- Stretch to Playhead

fn retime_to_time(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "layer.retimeToTime";
    let (cid, sel) = layers_p(s, p)?;
    let start = match str_p(p, "edge").unwrap_or("end") {
        "end" => false,
        "start" => true,
        _ => return Err(bad(C, "edge: end|start")),
    };
    let linear = match str_p(p, "curve").unwrap_or("keep") {
        "keep" => false,
        "linear" => true,
        _ => return Err(bad(C, "curve: keep|linear")),
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (fr, fd) = (comp.frame_rate, comp.frame_duration());
    let time = fr.snap_nearest(f_p(p, "time").map(Tick::from_seconds_f64).unwrap_or_else(|| s.time_of(cid)));
    if !comp.layers.iter().filter(|l| sel.contains(&l.id)).any(remappable) {
        return Err(bad(C, "retiming needs a footage or composition layer"));
    }
    // In a sequence's Edit view the clip's linked parts (detached sound, a group) retime with
    // it, about the same point, so they stay in sync (like `layer.timeStretch`).
    let seq = edit_view(s) && s.state.active_comp == Some(cid);
    let (ids, group) = if seq { retime_group(s, cid, &sel, if start { "out" } else { "in" }, time) } else { (sel.clone(), HashMap::new()) };
    // Each layer: the comp time that stays (the in point for `end`, the out point for `start`, of
    // the clip its group follows) and the factor that takes that clip's other edge to `time`.
    let mut plan: Vec<(LayerId, Tick, f64)> = vec![];
    for l in comp.layers.iter().filter(|l| ids.contains(&l.id)) {
        let lead = group.get(&l.id).and_then(|g| comp.layer(g.2)).unwrap_or(l);
        // A layer without its own time only retimes as part of a group (its points move).
        if !remappable(l) && !group.contains_key(&l.id) {
            continue;
        }
        let (anchor, new) = if start { (lead.out_point, lead.out_point - time) } else { (lead.in_point, time - lead.in_point) };
        let old = lead.out_point - lead.in_point;
        // The playhead is on the wrong side of the edge that stays: nothing to stretch to.
        if new < fd || old <= Tick::ZERO {
            continue;
        }
        plan.push((l.id, anchor, new.0 as f64 / old.0 as f64));
    }
    if plan.is_empty() {
        let side = if start { "before the out point" } else { "after the in point" };
        return Err(bad(C, format!("the time must be at least a frame {side}")));
    }
    let src_end = source_ends(s, &comp.layers.iter().filter(|l| ids.contains(&l.id)).collect::<Vec<_>>());
    s.edit("Stretch to Playhead", merge_p(p), |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let before: Vec<(LayerId, Tick, Tick)> = comp.layers.iter().filter(|l| ids.contains(&l.id)).map(|l| (l.id, l.in_point, l.out_point)).collect();
        for &(id, anchor, k) in &plan {
            let Some(l) = comp.layer_mut(id) else { continue };
            let (in0, out0) = (l.in_point, l.out_point);
            if remappable(l) {
                ensure_remap(l, src_end.get(&id).copied(), &mut next);
                let (la, lin, lout) = (l.layer_time(anchor), l.layer_time(in0), l.layer_time(out0));
                let Some(pr) = l.props.get_mut("timeRemap") else { continue };
                if linear {
                    // Two linear keys: what the old in and out points showed, at the new ones.
                    let (vin, vout) = (pr.value_at(lin), pr.value_at(lout));
                    let at = |t: Tick| la + scale(t - la, k);
                    pr.keys = vec![Keyframe::new(at(lin), vin), Keyframe::new(at(lout), vout)];
                    pr.keys.sort_by_key(|k| k.time);
                    pr.keys.dedup_by_key(|k| k.time);
                } else {
                    scale_keys(pr, la, k);
                }
            }
            l.in_point = fr.snap_nearest(anchor + scale(in0 - anchor, k));
            l.out_point = fr.snap_nearest(anchor + scale(out0 - anchor, k)).max(l.in_point + fd);
        }
        proj.next_id = next;
        if seq {
            fit_retimed(proj, cid, &before)?;
        }
        Ok(())
    })?;
    Ok(json!({"layers": plan.iter().map(|p| p.0.0).collect::<Vec<_>>(), "factor": plan.first().map(|p| p.2)}))
}

// ---------------------------------------------------------------- Add Speed Point

fn add_speed_point(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "layer.addSpeedPoint";
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let time = fr.snap_nearest(f_p(p, "time").map(Tick::from_seconds_f64).unwrap_or_else(|| s.time_of(cid)));
    let targets: Vec<&Layer> = comp.layers.iter().filter(|l| ids.contains(&l.id) && remappable(l) && l.in_point <= time && time < l.out_point).collect();
    if targets.is_empty() {
        return Err(bad(C, "the time must be inside a footage or composition layer"));
    }
    let src_end = source_ends(s, &targets);
    let targets: Vec<LayerId> = targets.iter().map(|l| l.id).collect();
    let added = s.edit("Add Speed Point", None, |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut added = vec![];
        for id in &targets {
            let Some(l) = comp.layer_mut(*id) else { continue };
            ensure_remap(l, src_end.get(id).copied(), &mut next);
            let lt = l.layer_time(time);
            let Some(pr) = l.props.get_mut("timeRemap") else { continue };
            if pr.keys.is_empty() {
                pr.keys.push(Keyframe::new(lt, pr.value.clone()));
                added.push(id.0);
            } else if insert_point(&mut pr.keys, lt) {
                added.push(id.0);
            }
        }
        proj.next_id = next;
        Ok(added)
    })?;
    Ok(json!({"layers": added}))
}

// ---------------------------------------------------------------- Reset Time

/// The frame rate of a layer's source (footage or precomp).
fn source_rate(s: &Session, l: &Layer) -> Option<FrameRate> {
    match &s.project.item(l.source.item()?)?.kind {
        ItemKind::Footage(f) => Some(f.frame_rate),
        ItemKind::Comp(c) => Some(c.frame_rate),
        _ => None,
    }
}

fn reset_time(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "layer.resetTime";
    let (cid, sel) = layers_p(s, p)?;
    let full = match str_p(p, "range").unwrap_or("shown") {
        "shown" => false,
        "full" => true,
        _ => return Err(bad(C, "range: shown|full")),
    };
    let keep_flow = b_p(p, "keepFlowRetime").unwrap_or(false);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (fr, fd, cdur) = (comp.frame_rate, comp.frame_duration(), comp.duration);
    let seq = edit_view(s) && s.state.active_comp == Some(cid);
    let ids = if seq { retime_group(s, cid, &sel, "in", s.time_of(cid)).0 } else { sel };
    let ectx = effectcraft_render::EvalCtx {
        project: &s.project,
        comp_id: cid,
        comp,
        time: Tick::ZERO,
        expr: s.expr.as_deref(),
        footage: Some(s.footage.as_ref()),
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    let layers: Vec<&Layer> = comp.layers.iter().filter(|l| ids.contains(&l.id) && remappable(l)).collect();
    let ends = source_ends(s, &layers);
    let plan: Vec<(LayerId, Tick, Tick)> = layers
        .iter()
        .filter_map(|l| {
            let (s0, s1) = match ends.get(&l.id) {
                Some(&d) if full && d > Tick::ZERO => (Tick::ZERO, d),
                _ => shown_range(l, fr, &|t| ectx.at(t).source_time(l))?,
            };
            // A remap's rounding (its values are seconds) doesn't move the start off its source
            // frame.
            let snapped = source_rate(s, l).map(|r| r.snap_nearest(s0)).filter(|n| (*n - s0).0.abs() <= fd.0 / 1000).unwrap_or(s0);
            Some((l.id, snapped, s1 + (snapped - s0)))
        })
        .collect();
    if plan.is_empty() {
        return Err(bad(C, "resetting time needs a footage or composition layer"));
    }
    s.edit("Reset Time", None, |proj, st| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let before: Vec<(LayerId, Tick, Tick)> = comp.layers.iter().filter(|l| ids.contains(&l.id)).map(|l| (l.id, l.in_point, l.out_point)).collect();
        for &(id, s0, s1) in &plan {
            let Some(l) = comp.layer_mut(id) else { continue };
            let inp = l.in_point;
            l.stretch = 100.0;
            l.start_time = inp - s0;
            l.out_point = (inp + (s1 - s0)).min(cdur).max(inp + fd);
            l.props.children.retain(|c| c.match_id() != "timeRemap");
            l.switches.frame_blend = FrameBlend::Off;
            if !keep_flow && let Some(fx) = l.props.sub_mut("effects") {
                fx.children.retain(|c| !matches!(c, Node::Group(g) if matches!(&g.kind, GroupKind::Effect { effect } if effect == FLOW_RETIME)));
            }
        }
        // The removed properties and their keys leave the selection (`disable_time_remap`).
        let gone = |lid: LayerId, uid| plan.iter().any(|p| p.0 == lid) && comp.layer(lid).is_none_or(|l| l.props.find(uid).is_none());
        st.selected_props.retain(|(l, u)| !gone(*l, *u));
        st.selected_keys.retain(|k| !gone(k.layer, k.prop));
        if seq {
            fit_retimed(proj, cid, &before)?;
        }
        Ok(())
    })?;
    Ok(json!({"layers": plan.iter().map(|p| p.0.0).collect::<Vec<_>>()}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "layer.retimeToTime",
            "Stretch to Playhead",
            ["Clip", "Speed"],
            None,
            "{layers?, edge?: end|start (the out or in point moves to `time`, the other stays), time? (s, default the current time), curve?: keep|linear, merge?}: retimes through Time Remap (turned on when off; every key is rescaled about the edge that stays, eases kept), so the Graph Editor can shape it; the plain Time Stretch version is layer.stretchOutToTime (Cmd+Alt+,) / layer.stretchInToTime (Cmd+Shift+,)",
            has_layers,
            retime_to_time
        ),
        cmd!(
            "layer.addSpeedPoint",
            "Add Speed Point",
            ["Clip", "Speed"],
            None,
            "{layers?, time? (s, default the current time)}: a Time Remap key showing the current source time (Time Remap turned on when off); the curve is unchanged",
            has_layers,
            add_speed_point
        ),
        cmd!(
            "layer.resetTime",
            "Reset Time",
            ["Clip", "Speed"],
            None,
            "{layers?, range?: shown|full (the source range the layer showed, or the whole source), keepFlowRetime?: bool}: 100 % speed from the in point, Time Remap off, Frame Blending off, Flow Retime removed",
            has_layers,
            reset_time
        ),
    ]
}

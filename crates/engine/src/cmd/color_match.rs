//! `color.match` (a clip's right-click ▸ Match Colour to…, the Layer view's layer
//! menu): the target clips' white balance, exposure, contrast and saturation set to match a
//! reference clip, as Lumetri Color's Basic Correction values, in one undo step. The reference is
//! read as it shows (its source, masks and every effect); each target is read just before its own
//! first Lumetri Color, which gets the values (one is appended when it has none), so a second
//! match replaces the first instead of stacking on it. The statistics and the solve are
//! `effectcraft_effects::color_match`; this file holds the spec, the parsing and the edit.

use effectcraft_effects::color_match::{self as cm, Encoding, LUMETRI, Stats};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::build::Ids;
use effectcraft_project::edit_sequence::source_has_video;
use effectcraft_project::{Comp, ItemId, Layer, LayerId, LayerSource, Project, Uid};
use effectcraft_render::{EvalCtx, RenderOpts, Renderer};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, bad, comp_id, has_comp, layer_mut, resolve_layer};
use crate::{EngineError, Result, Session, cmd};

const CMD: &str = "color.match";

/// Whether `l` has a picture a match can read or grade: a footage (with video, a still or a
/// sequence), precomp or solid layer that isn't an adjustment, FX or caption layer, nor a clip's
/// sound-only part.
pub fn can_match(project: &Project, l: &Layer) -> bool {
    matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. } | LayerSource::Solid { .. })
        && source_has_video(project, l)
        // Hollistic: an adjustment layer on a video track is a clip now, not an FX layer, so
        // `source_has_video` no longer leaves it out.
        && !l.switches.adjustment
        && l.caption.is_none()
        && l.clip.as_ref().is_none_or(|c| c.video.is_some())
        && l.effects().is_some()
}

/// The comp time a layer is read at: `at` when the layer shows then, else the middle of its span.
fn read_time(l: &Layer, at: Tick) -> Tick {
    if l.is_active_at(at) { at } else { Tick(l.in_point.0 / 2 + l.out_point.0 / 2) }
}

/// The index (among the layer's effects) of its first Lumetri Color and its uid, if it has one.
fn first_lumetri(l: &Layer) -> Option<(usize, Uid)> {
    l.effects()?.groups().enumerate().find(|(_, g)| g.match_id == LUMETRI).map(|(i, g)| (i, g.uid))
}

/// A renderer over the session's footage and layer cache.
fn renderer(s: &Session) -> Renderer<'_> {
    let mut r = Renderer::new(&s.project, s.footage.as_ref(), RenderOpts::default());
    r.expr = s.expr.as_deref();
    r.cache = Some(&s.layer_cache);
    r
}

/// The reference: `{layer|clip, comp?, time?}` or a bare layer reference, in `default` comp.
fn reference_p(s: &Session, p: &Value, default: ItemId) -> Result<(ItemId, LayerId, Option<Tick>)> {
    let r = p.get("reference").filter(|v| !v.is_null()).ok_or_else(|| bad(CMD, "missing `reference` ({layer, time?})"))?;
    let (cid, v, time) = match r {
        Value::Object(_) => {
            let cid = if r.get("comp").is_some() { comp_id(s, r)? } else { default };
            let v = r.get("layer").or_else(|| r.get("clip")).ok_or_else(|| bad(CMD, "`reference` needs `layer` (or `clip`)"))?;
            let time = match r.get("time") {
                Some(t) => {
                    Some(t.as_f64().filter(|t| t.is_finite()).map(Tick::from_seconds_f64).ok_or_else(|| bad(CMD, "`reference.time` is a number of seconds"))?)
                }
                None => None,
            };
            (cid, v, time)
        }
        v => (default, v, None),
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lid = resolve_layer(comp, v).ok_or_else(|| bad(CMD, format!("no reference layer {v}")))?;
    Ok((cid, lid, time))
}

/// The reference's statistics as it shows at `time` (default: the playhead, else its middle).
fn reference_stats(s: &Session, cid: ItemId, lid: LayerId, time: Option<Tick>, enc: Encoding) -> Result<Stats> {
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(lid).ok_or_else(|| bad(CMD, "the reference layer is gone"))?;
    if !can_match(&s.project, l) {
        return Err(bad(CMD, format!("“{}” has no picture to match to (pick a footage, precomp or solid clip)", l.name)));
    }
    let t = match time {
        Some(t) if !l.is_active_at(t) => return Err(bad(CMD, format!("“{}” isn't in the composition at that time", l.name))),
        Some(t) => t,
        None => read_time(l, s.time_of(cid)),
    };
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, t) };
    let r = renderer(s);
    let buf = effectcraft_render::ai::locally(|| r.content_buf(&ctx, l)).ok_or_else(|| bad(CMD, format!("“{}” shows no picture there", l.name)))?;
    cm::stats(&cm::sample(&buf.img), enc).ok_or_else(|| bad(CMD, format!("“{}” is transparent there: nothing to match to", l.name)))
}

/// One target's solved values.
struct Plan {
    lid: LayerId,
    /// Its first Lumetri Color, or `None` to append one.
    uid: Option<Uid>,
    size: [f64; 2],
    lt: Tick,
    basic: cm::Basic,
    solved: cm::Solved,
}

/// Solve one target against `goal` (an error says why it can't be matched).
fn plan(s: &Session, cid: ItemId, comp: &Comp, lid: LayerId, goal: &Stats, enc: Encoding) -> Result<Plan> {
    let l = comp.layer(lid).ok_or_else(|| bad(CMD, format!("no layer {}", lid.0)))?;
    if l.switches.locked {
        return Err(bad(CMD, format!("“{}” is locked", l.name)));
    }
    if !can_match(&s.project, l) {
        return Err(bad(CMD, format!("“{}” has no picture to match (footage, precomp and solid clips)", l.name)));
    }
    let t = read_time(l, s.time_of(cid));
    let lt = l.layer_time(t);
    let fx_count = l.effects().map(|fx| fx.groups().count()).unwrap_or(0);
    let lumetri = first_lumetri(l);
    let size = effectcraft_render::effect_bounds(&s.project, comp, l).0;
    let own = lumetri.and_then(|(_, uid)| l.props.find_group(uid)).map(|g| effectcraft_effects::flatten_params(g, &mut |pr| pr.value_at(lt)));
    let params = cm::lumetri_params(own.as_ref(), size);
    let ctx = EvalCtx { expr: s.expr.as_deref(), ..EvalCtx::new(&s.project, cid, comp, t) };
    let r = renderer(s);
    let before = lumetri.map_or(fx_count, |(i, _)| i);
    let input = effectcraft_render::ai::locally(|| r.layer_input(&ctx, l, before)).ok_or_else(|| bad(CMD, format!("“{}” shows no picture there", l.name)))?;
    let solved = cm::solve(&input.img, &params, goal, enc).ok_or_else(|| bad(CMD, format!("“{}” is transparent there: nothing to match", l.name)))?;
    Ok(Plan { lid, uid: lumetri.map(|(_, u)| u), size, lt, basic: solved.basic, solved })
}

/// `color.match {reference: {layer|clip, comp?, time?} | layer, targets?: [layer…], comp?}`.
fn run(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let (rcid, rlid, rtime) = reference_p(s, p, cid)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let targets: Vec<LayerId> = match p.get("targets").or_else(|| p.get("layers")) {
        Some(Value::Array(a)) => a.iter().map(|v| resolve_layer(comp, v).ok_or_else(|| bad(CMD, format!("no target layer {v}")))).collect::<Result<_>>()?,
        Some(v) if !v.is_null() => vec![resolve_layer(comp, v).ok_or_else(|| bad(CMD, format!("no target layer {v}")))?],
        _ => s.state.selected_layers.iter().copied().filter(|l| comp.layer(*l).is_some()).collect(),
    };
    let mut seen = std::collections::HashSet::new();
    let targets: Vec<LayerId> = targets.into_iter().filter(|l| !(rcid == cid && *l == rlid) && seen.insert(*l)).collect();
    if targets.is_empty() {
        return Err(bad(CMD, "select the clips to match (other than the reference)"));
    }
    let pipe = effectcraft_render::color::Pipe::of(&s.project.settings);
    let enc = Encoding::of(pipe.space, pipe.linear);
    let goal = reference_stats(s, rcid, rlid, rtime, enc)?;
    let plans: Vec<Plan> = targets.iter().map(|lid| plan(s, cid, comp, *lid, &goal, enc)).collect::<Result<_>>()?;
    let spec = effectcraft_effects::find(LUMETRI).ok_or_else(|| EngineError::Other("Lumetri Color is missing".into()))?;
    let uids = s.edit("Match Colour", None, |proj, st| {
        let mut uids = Vec::with_capacity(plans.len());
        for pl in &plans {
            let mut next = proj.next_id;
            let l = layer_mut(proj, cid, pl.lid)?;
            let fx = l.props.sub_mut("effects").ok_or_else(|| bad(CMD, "this layer has no effects"))?;
            let uid = match pl.uid {
                Some(uid) => uid,
                None => {
                    let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, pl.size);
                    let uid = g.uid;
                    fx.children.push(g.into());
                    uid
                }
            };
            let g = fx.find_group_mut(uid).ok_or_else(|| bad(CMD, "the Lumetri Color effect is gone"))?;
            g.enabled = true;
            for (id, v) in pl.basic.values() {
                let pr = g.prop_mut(id).ok_or_else(|| bad(CMD, format!("Lumetri Color has no `{id}`")))?;
                pr.set_value_at(pl.lt, KV::Scalar(v));
            }
            proj.next_id = proj.next_id.max(next);
            uids.push(uid);
        }
        // Effect Controls shows the last target's Lumetri Color.
        if let (Some(pl), Some(uid)) = (plans.last(), uids.last()) {
            st.selected_props = vec![(pl.lid, *uid)];
        }
        Ok(uids)
    })?;
    let rows: Vec<Value> = plans
        .iter()
        .zip(&uids)
        .map(|(pl, uid)| {
            let b = pl.basic;
            json!({
                "layer": pl.lid.0, "effect": uid, "added": pl.uid.is_none(),
                "temperature": b.temperature, "tint": b.tint, "exposure": b.exposure, "contrast": b.contrast, "saturation": b.saturation,
                "keptContrast": pl.solved.flat_tone, "keptSaturation": pl.solved.flat_colour,
                "mean": pl.solved.after.mean, "meanBefore": pl.solved.before.mean,
            })
        })
        .collect();
    Ok(
        json!({"reference": {"comp": rcid.0, "layer": rlid.0, "mean": goal.mean, "lSpread": goal.l_spread, "chromaSpread": goal.chroma_spread}, "targets": rows}),
    )
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "color.match",
        "Match Colour",
        [],
        None,
        "{reference: {layer|clip, comp?, time? (comp seconds; default the playhead if the clip shows there, else its middle)} | layer, targets?: [layer…] (default the selection), comp?} → {reference: {layer, mean, lSpread, chromaSpread}, targets: [{layer, effect, added, temperature, tint, exposure, contrast, saturation, keptContrast, keptSaturation, mean, meanBefore}]} — each target's first Lumetri Color (appended when it has none) gets the white balance, exposure, contrast and saturation that match the reference as it shows, read before that Lumetri; one undo step",
        has_comp,
        run
    )]
}

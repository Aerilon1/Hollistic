//! Fill Gap (a black solid or the previous clip's last frame across a gap) and
//! Extend Precomp Duration (the inner comp grows so its clip can be trimmed out further).

use super::*;

use effectcraft_sequence_edit::gap_at;

/// `clip.fillGap {lane, time, with: solid | freeze}`: a black solid clip spanning the gap on
/// that video track, or the previous clip's last frame held across it (Hold Last Frame).
pub(super) fn fill_gap(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "clip.fillGap";
    let cid = seq_id(s, p, cmd)?;
    if audio_p(p) {
        return Err(bad(cmd, "video tracks only"));
    }
    let lane = p.get("lane").and_then(Value::as_u64).unwrap_or(0).min(64) as u16;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    let t = tick_p(p, "time").unwrap_or_else(|| s.time_of(cid));
    let edit = comp.edit.clone().unwrap_or_default();
    if let Some(name) = locked_track(&edit, false, Some(lane)) {
        return Err(bad(cmd, format!("the track {name} is locked")));
    }
    let (a, b, prev) = gap_at(&s.project, &comp, lane, t, cmd)?;
    match str_p(p, "with").unwrap_or("solid") {
        "freeze" => {
            let prev = prev.ok_or_else(|| bad(cmd, "no clip before the gap to freeze"))?;
            s.execute("clip.holdLastFrame", json!({"comp": cid.0, "layers": [prev.0], "length": secs(b - a)}))?;
            Ok(json!({"layer": prev.0, "filled": secs(b - a)}))
        }
        "solid" => {
            let (w, h) = (comp.width, comp.height);
            let id = s.edit("Fill Gap", None, |proj, _| {
                // A black solid of the sequence's size: the project's own when it has one.
                let black = proj.items.iter().find_map(|(id, it)| match &it.kind {
                    ItemKind::Solid(so) if so.color == [0.0; 3] && (so.width, so.height) == (w, h) => Some(*id),
                    _ => None,
                });
                let sid = match black {
                    Some(id) => id,
                    None => {
                        let folder = proj.folder_named("Solids").unwrap_or_else(|| proj.add_item("Solids", Label::Yellow, None, ItemKind::Folder));
                        let solid = effectcraft_project::Solid { color: [0.0; 3], width: w, height: h, pixel_aspect: 1.0 };
                        proj.add_item("Black Solid", Label::Red, Some(folder), ItemKind::Solid(solid))
                    }
                };
                let name = proj.item(sid).map(|i| i.name.clone()).unwrap_or_else(|| "Black Solid".into());
                let mut l = build::layer(proj, &comp, &name, LayerSource::Solid { item: sid }, (w, h), Some(b - a));
                l.start_time = a;
                l.in_point = a;
                l.out_point = b;
                l.clip = Some(ClipMeta { video: Some(lane), ..ClipMeta::default() });
                let id = l.id;
                with_seq(proj, cid, true, |_, c, _| {
                    c.layers.insert(0, l);
                    Ok(())
                })?;
                Ok(id)
            })?;
            Ok(json!({"layer": id.0, "filled": secs(b - a)}))
        }
        _ => Err(bad(cmd, "with: solid | freeze")),
    }
}

/// `clip.extendPrecomp {layer?, seconds?}`: the precomp clip's inner comp grows by `seconds`, by
/// default enough that the clip can be trimmed out to the end of the sequence.
pub(super) fn extend_precomp(s: &mut Session, p: &Value) -> Result<Value> {
    let cmd = "clip.extendPrecomp";
    let cid = seq_id(s, p, cmd)?;
    let (_, sel) = layers_p(s, p)?;
    let id = match p.get("layer").and_then(Value::as_u64) {
        Some(v) => LayerId(v),
        None => *sel.first().ok_or_else(|| bad(cmd, "select a precomp clip"))?,
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let l = comp.layer(id).ok_or_else(|| bad(cmd, "no such clip"))?;
    let LayerSource::Comp { item } = l.source else { return Err(bad(cmd, "the clip is not a precomp")) };
    let inner = s.project.comp(item).ok_or(EngineError::NoComp)?;
    let fr = inner.frame_rate;
    let new = match tick_p(p, "seconds") {
        Some(d) if d <= Tick::ZERO => return Err(bad(cmd, "seconds: more than 0")),
        Some(d) => inner.duration + d,
        None => {
            // The inner time at the sequence's end (both ends for a reversed clip).
            let need = l.layer_time(comp.duration).max(l.layer_time(Tick::ZERO));
            if need <= inner.duration {
                return Err(bad(cmd, "the precomp already reaches the end of the sequence: give `seconds`"));
            }
            need
        }
    };
    let new = ceil_frame(fr, new).max(inner.duration + fr.frame_duration());
    s.edit("Extend Precomp Duration", None, |proj, _| {
        let c = proj.comp_mut(item).ok_or(EngineError::NoComp)?;
        let old = c.duration;
        c.duration = new;
        if c.work_area.1 >= old {
            c.work_area.1 = new;
        }
        Ok(())
    })?;
    Ok(json!({"comp": item.0, "duration": secs(new)}))
}

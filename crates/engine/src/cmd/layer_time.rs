//! Layer ▸ Time: Time Stretch, Time-Reverse Layer, Enable Time Remapping, Freeze Frame and
//! Freeze on Last Frame.
//!
//! Time Remap is a `timeRemap` property at the top of the layer's tree whose value is the
//! source time (seconds) to show; its keys live in layer time like every other property.

use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::build::Ids;
use effectcraft_project::{Layer, LayerId, LayerSource, Node, ParamUi, Property};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, f_p, has_layers, layers_p, str_p};
use crate::{EngineError, KeyRef, Result, Session, cmd};

/// Layers whose source has its own time (precomps and footage) can be remapped.
fn remappable(l: &Layer) -> bool {
    matches!(l.source, LayerSource::Comp { .. } | LayerSource::Footage { .. })
}

fn time_stretch(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, ids) = layers_p(s, p)?;
    let reverse = str_p(p, "op") == Some("reverse");
    // Hollistic: `stretch` (or After Effects' `percent`) is the Stretch Factor, the length in
    // percent (200 = half speed); `speed` is the playback speed in percent (200 = twice as fast,
    // half as long). Negative values play the clip backwards.
    let pct = match (f_p(p, "speed"), f_p(p, "stretch").or(f_p(p, "percent"))) {
        (Some(v), _) => {
            let max = 10_000.0 / effectcraft_project::limits::MIN_STRETCH;
            let min = 10_000.0 / effectcraft_project::limits::MAX_STRETCH;
            if !v.is_finite() || !(min..=max).contains(&v.abs()) {
                return Err(bad("layer.timeStretch", format!("the speed must be from {min:.2} % to {max} % (negative plays backwards)")));
            }
            // In range already; the clamp only takes away the division's rounding at the ends.
            Some(effectcraft_project::limits::stretch(10_000.0 / v))
        }
        (None, pct) => pct,
    };
    let dur = f_p(p, "duration");
    // Hollistic: a length is more than nothing (`duration: -5` made the clip one frame long).
    if dur.is_some_and(|d| !d.is_finite() || d <= 0.0) {
        return Err(bad("layer.timeStretch", "the duration must be more than 0 seconds"));
    }
    let hold = str_p(p, "hold").unwrap_or("in").to_string();
    let preserve = b_p(p, "preservePitch"); // Preserve Pitch (read before `to`)
    // `to`: stretch so the In (or Out) point lands on the current time, the other point held.
    let to = str_p(p, "to").map(str::to_string);
    if to.as_deref().is_some_and(|t| t != "in" && t != "out") {
        return Err(bad("layer.timeStretch", "to: in|out"));
    }
    // The time of the comp this acts on, not the active comp's.
    let cti = s.time_of(cid);
    let comp_rate = s.project.comp(cid).ok_or(EngineError::NoComp)?.frame_rate;
    let fd = comp_rate.frame_duration();
    // A sequence's Edit view keeps a retimed clip off the next one (`fit_retimed`).
    let seq = !reverse && super::edit_tracks::edit_view(s) && s.state.active_comp == Some(cid);
    // And its linked parts (detached sound, a group) retime with it, held at one
    // time for the whole group, so they stay in sync.
    // With `to`, the group is held at the end that doesn't move.
    let group_mode = match to.as_deref() {
        Some("in") => "out",
        Some(_) => "in",
        None => hold.as_str(),
    };
    let (ids, group_hold) = if seq { super::edit_clips::retime_group(s, cid, &ids, group_mode, cti) } else { (ids, Default::default()) };
    // For every retimed layer with sound (a group's detached sound too).
    let preserve = preserve.map(|on| (on, super::audio_pitch::sound_layers(s, cid, &ids)));
    // Hollistic: each clip's source frame (its footage's or precomp's frame duration) and the
    // end of its media (a file that doesn't loop, a precomp; none with Time Remap).
    let src_frame: std::collections::HashMap<LayerId, (Tick, Option<Tick>)> = s
        .project
        .comp(cid)
        .map(|c| {
            c.layers
                .iter()
                .filter(|l| ids.contains(&l.id))
                .filter_map(|l| {
                    let (rate, end) = match &s.project.item(l.source.item()?)?.kind {
                        effectcraft_project::ItemKind::Footage(f) if f.kind != effectcraft_project::FootageKind::Still => {
                            (f.frame_rate, (f.loop_count <= 1 && f.duration > Tick::ZERO).then_some(f.duration))
                        }
                        effectcraft_project::ItemKind::Comp(c) => (c.frame_rate, (c.duration > Tick::ZERO).then_some(c.duration)),
                        _ => return None,
                    };
                    let end = end.filter(|_| l.props.get("timeRemap").is_none());
                    Some((l.id, (rate.frame_duration(), end)))
                })
                .collect()
        })
        .unwrap_or_default();
    s.edit(if reverse { "Reverse Clip" } else { "Time Stretch" }, None, |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let before: Vec<(LayerId, Tick, Tick)> = comp.layers.iter().filter(|l| ids.contains(&l.id)).map(|l| (l.id, l.in_point, l.out_point)).collect();
        for l in comp.layers.iter_mut_where(|l| ids.contains(&l.id)) {
            if let Some((on, sound)) = &preserve
                && sound.contains(&l.id)
            {
                effectcraft_project::audio_pitch::set_preserve_pitch(l, *on, || Ids(&mut next).alloc());
            }
            let old = l.stretch;
            if reverse {
                // Keep the in/out points; play the visible span backwards.
                let last = l.layer_time(l.out_point - fd);
                l.stretch = -old;
                l.start_time = l.in_point - Tick((last.0 as f64 * l.stretch / 100.0).round() as i64);
                continue;
            }
            // A group's parts take the selected clip's speed change (and, with `to`,
            // its points: the group is held at its other end).
            let group = group_hold.get(&l.id).copied();
            let span = group.map(|g| g.1).unwrap_or((l.out_point - l.in_point).seconds());
            let (pin, pout) = group.and_then(|g| before.iter().find(|b| b.0 == g.2)).map(|b| (b.1, b.2)).unwrap_or((l.in_point, l.out_point));
            let (dur, hold) = match to.as_deref() {
                Some("in") => (Some((pout - cti).seconds()), "out"),
                Some(_) => (Some((cti - pin).seconds()), "in"),
                None => (dur, hold.as_str()),
            };
            // The current time is on the wrong side of the held point: nothing to stretch to.
            if to.is_some() && dur.is_some_and(|d| d < fd.seconds()) {
                continue;
            }
            let pct = if to.is_some() { None } else { pct };
            let new = match (pct, dur) {
                (Some(v), _) => v,
                (None, Some(d)) if span > 0.0 => old * d / span,
                _ => old,
            };
            if !new.is_finite() {
                return Err(bad("layer.timeStretch", "the stretch factor must be a number"));
            }
            if new.abs() < 1.0 {
                return Err(bad("layer.timeStretch", "the stretch factor must be at least 1 %"));
            }
            // After Effects' largest stretch; a project file holds no more either.
            if new.abs() > effectcraft_project::limits::MAX_STRETCH {
                return Err(bad("layer.timeStretch", "the stretch factor must be at most 9900 %"));
            }
            // Hollistic: in a sequence a change of sign is Reverse at the new speed: the clip keeps
            // its source range and plays it backwards (flipped around the hold point, as in After
            // Effects, it ran onto the clip before and lost three quarters of its footage).
            let flip = seq && new.signum() != old.signum();
            let new = if flip { -new } else { new };
            // The hold point keeps showing the same layer time.
            let h = match hold {
                _ if group.is_some() => group.map(|g| g.0).unwrap_or(l.in_point),
                "current" => cti,
                "out" => l.out_point,
                _ => l.in_point,
            };
            let lt_h = l.layer_time(h);
            let (mut lin, mut lout) = (l.layer_time(l.in_point), l.layer_time(l.out_point));
            // Hollistic: in a sequence the clip shows whole source frames: its source span is
            // rounded back to them before the new length is worked out, so repeated speed changes
            // don't creep a frame at a time (the snapped out point read back a little more or
            // less source every time). The held end keeps its source frame.
            let (sfd, media_end) = src_frame.get(&l.id).copied().unwrap_or((Tick::ZERO, None));
            if seq && sfd.0 > 0 {
                let span = Tick(((lout - lin).0 as f64 / sfd.0 as f64).round() as i64 * sfd.0);
                if hold == "out" && group.is_none() {
                    lin = lout - span;
                } else {
                    lout = lin + span;
                }
            }
            // Hollistic: never past the end of the media (or before its start): the rounding
            // above and the frame snap below could add a frame the file doesn't have.
            if let Some(end) = media_end {
                let (lo, hi) = if lin <= lout { (&mut lin, &mut lout) } else { (&mut lout, &mut lin) };
                *hi = (*hi).min(end);
                *lo = (*lo).max(Tick::ZERO).min(*hi);
            }
            l.stretch = new;
            l.start_time = h - Tick((lt_h.0 as f64 * new / 100.0).round() as i64);
            let (a, b) = (l.comp_time(lin), l.comp_time(lout));
            let fr = comp_rate;
            l.in_point = fr.snap_nearest(a.min(b));
            l.out_point = fr.snap_nearest(a.max(b)).max(l.in_point + fr.frame_duration());
            // The snap rounds to the nearest frame: a first or last frame that would show a
            // moment the file doesn't have (at or past its end, before its start) goes. (The end
            // of the last frame may pass the file's end: that frame shows its start.)
            if let Some(end) = media_end {
                // (half a millisecond of source time absorbs the stretch's rounding)
                let slack = Tick::from_seconds_f64(0.0005);
                let missing = |l: &Layer, t: Tick| {
                    let src = l.layer_time(t);
                    src >= end - slack || src < Tick::ZERO - slack
                };
                let frame = fr.frame_duration();
                if missing(l, l.out_point - frame) && l.out_point - frame > l.in_point {
                    l.out_point -= frame;
                }
                if missing(l, l.in_point) && l.in_point + frame < l.out_point {
                    l.in_point += frame;
                }
            }
            if flip {
                // As Time-Reverse Layer: the same in and out points, the span played backwards.
                let last = l.layer_time(l.out_point - fd);
                l.stretch = -l.stretch;
                l.start_time = l.in_point - Tick((last.0 as f64 * l.stretch / 100.0).round() as i64);
            }
        }
        proj.next_id = proj.next_id.max(next);
        if seq {
            super::edit_tracks::fit_retimed(proj, cid, &before)?;
        } else {
            // And a Layer-view stretch that ran a sequence's clip onto the next one.
            super::seq_layer_view::fit_stretch(proj, cid, &before)?;
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

fn remap_prop(ids: &mut Ids) -> Property {
    let mut p = ids.prop("timeRemap", "Time Remap", KV::Scalar(0.0)).with_ui(ParamUi::Number);
    p.ui = ParamUi::Number;
    p
}

/// Source time (seconds) a layer shows at comp time `t` without remapping.
fn source_secs(l: &Layer, t: Tick) -> f64 {
    l.layer_time(t).seconds()
}

fn enable_time_remap(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, ids) = layers_p(s, p)?;
    let want = b_p(p, "value");
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if !comp.layers.iter().filter(|l| ids.contains(&l.id)).any(remappable) {
        return Err(bad("layer.enableTimeRemap", "time remapping needs a footage or composition layer"));
    }
    // Each layer's source duration (stills have none): a layer extended past it ends its remap
    // at the source's end, where its last frame starts to hold (After Effects).
    let src_end: Vec<(LayerId, Tick)> =
        comp.layers.iter().filter(|l| ids.contains(&l.id)).filter_map(|l| Some((l.id, l.source.item().and_then(|i| s.project.item(i))?.duration()?))).collect();
    let on = s.edit("Enable Time Remapping", None, |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        let mut on = false;
        for l in comp.layers.iter_mut_where(|l| ids.contains(&l.id) && remappable(l)) {
            let has = l.props.get("timeRemap").is_some();
            let target = want.unwrap_or(!has);
            on |= target;
            if target && !has {
                let mut pr = remap_prop(&mut Ids(&mut next));
                let (lin, lout) = (l.layer_time(l.in_point), l.layer_time(l.out_point));
                let (a, mut b) = (lin.min(lout), lin.max(lout));
                if let Some((_, end)) = src_end.iter().find(|(id, _)| *id == l.id)
                    && lin <= lout
                    && *end > a
                {
                    b = b.min(*end);
                }
                pr.value = KV::Scalar(source_secs(l, l.in_point));
                pr.keys = vec![Keyframe::new(a, KV::Scalar(a.seconds())), Keyframe::new(b, KV::Scalar(b.seconds()))];
                // A reversed layer takes the same identity keys (key `a` = its out point's
                // layer time, key `b` = its in point's): the old last-frame value there shifted every
                // frame between the keys by up to a frame.
                l.props.children.insert(0, Node::Prop(pr));
            } else if !target && has {
                l.props.children.retain(|c| c.match_id() != "timeRemap");
            }
        }
        proj.next_id = next;
        Ok(on)
    })?;
    Ok(json!(on))
}

/// Layers of the active comp whose Time Remap property is selected with all of its keys (clicking
/// its name selects them all, and a key selects its property): Edit ▸ Clear turns their time
/// remapping off instead of deleting the keys or the layer.
pub(crate) fn selected_time_remap(s: &Session) -> Vec<LayerId> {
    let Some(comp) = s.active_comp() else { return vec![] };
    let st = &s.state;
    st.selected_props
        .iter()
        .filter(|(lid, uid)| {
            comp.layer(*lid)
                .and_then(|l| l.props.get("timeRemap"))
                .filter(|pr| pr.uid == *uid)
                .is_some_and(|pr| pr.keys.iter().all(|k| st.selected_keys.contains(&KeyRef { layer: *lid, prop: *uid, time: k.time })))
        })
        .map(|(lid, _)| *lid)
        .collect()
}

/// Turn time remapping off on `layers` (one undo step) and drop the removed property and its
/// keys from the selection.
pub(crate) fn disable_time_remap(s: &mut Session, layers: &[LayerId]) -> Result<Value> {
    let ids: Vec<u64> = layers.iter().map(|l| l.0).collect();
    let r = s.execute("layer.enableTimeRemap", json!({"layers": ids, "value": false}))?;
    let comp = s.active_comp();
    let gone = |lid: LayerId, uid: u64| layers.contains(&lid) && comp.and_then(|c| c.layer(lid)).is_none_or(|l| l.props.find(uid).is_none());
    let (props, keys): (Vec<_>, Vec<_>) = (
        s.state.selected_props.iter().copied().filter(|(l, u)| !gone(*l, *u)).collect(),
        s.state.selected_keys.iter().copied().filter(|k| !gone(k.layer, k.prop)).collect(),
    );
    s.state.selected_props = props;
    s.state.selected_keys = keys;
    Ok(r)
}

/// Freeze Frame: time remapping holding the current source frame for the whole layer.
fn freeze(s: &mut Session, p: &Value, last: bool) -> Result<Value> {
    let (cid, ids) = layers_p(s, p)?;
    // The time of the comp this acts on, not the active comp's.
    let cti = s.time_of(cid);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (fd, cdur) = (comp.frame_duration(), comp.duration);
    if !comp.layers.iter().filter(|l| ids.contains(&l.id)).any(remappable) {
        return Err(bad("layer.freezeFrame", "freezing needs a footage or composition layer"));
    }
    // What each layer shows now (honouring an existing remap) — evaluated before the edit.
    let ectx = effectcraft_render::EvalCtx {
        project: &s.project,
        comp_id: cid,
        comp,
        time: cti,
        expr: s.expr.as_deref(),
        footage: Some(s.footage.as_ref()),
        property_overrides: &[],
        media_overrides: &[],
        reads: None,
    };
    let now: Vec<(effectcraft_project::LayerId, f64)> = comp
        .layers
        .iter()
        .filter(|l| ids.contains(&l.id) && remappable(l))
        .map(|l| {
            let at = if last { ectx.at(l.out_point - fd) } else { ectx };
            (l.id, at.source_time(l).seconds())
        })
        .collect();
    s.edit(if last { "Freeze On Last Frame" } else { "Freeze Frame" }, None, |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for (lid, src) in &now {
            let Some(l) = comp.layer_mut(*lid) else { continue };
            if l.props.get("timeRemap").is_none() {
                l.props.children.insert(0, Node::Prop(remap_prop(&mut Ids(&mut next))));
            }
            let lt = if last { l.layer_time(l.out_point - fd) } else { l.layer_time(cti) };
            let lin = l.layer_time(l.in_point);
            let pr = l.props.get_mut("timeRemap").ok_or(EngineError::NoComp)?;
            pr.value = KV::Scalar(*src);
            if last && l.stretch < 0.0 {
                // A reversed layer runs down its layer time (the in point has the largest),
                // so its last frame is the earliest key and the time before that key (after the
                // old out point) already holds it.
                pr.keys = vec![Keyframe::new(lt.min(lin), KV::Scalar(*src)), Keyframe::new(lin.max(lt), KV::Scalar(lin.max(lt).seconds()))];
                pr.keys.dedup_by_key(|k| k.time);
                l.out_point = cdur;
            } else if last {
                // Play normally up to the last frame, then hold it to the end of the comp.
                let mut end = Keyframe::new(lt.max(lin), KV::Scalar(*src));
                end.out_interp = effectcraft_keyframe::Interp::Hold;
                pr.keys = vec![Keyframe::new(lin.min(lt), KV::Scalar(lin.min(lt).seconds())), end];
                pr.keys.dedup_by_key(|k| k.time);
                l.out_point = cdur;
            } else {
                pr.keys = vec![Keyframe::new(lt, KV::Scalar(*src)).hold()];
            }
        }
        proj.next_id = next;
        Ok(())
    })?;
    Ok(Value::Null)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "layer.timeStretch",
            "Time Stretch...",
            [],
            None,
            "{layers?, stretch? | percent? (Stretch Factor %: 200 = half speed) | speed? (playback speed %: 200 = twice as fast) | duration? (s, more than 0), hold?: in|current|out, op?: reverse, preservePitch?: bool (custom: keep the sound's pitch, layers with sound)}",
            has_layers,
            time_stretch
        ),
        cmd!("layer.stretchInToTime", "Stretch Layer In Point to Current Time", [], Some("Cmd+Shift+,"), "{layers?}", has_layers, |s, p| {
            let mut p = if p.is_object() { p.clone() } else { json!({}) };
            p["to"] = json!("in");
            time_stretch(s, &p)
        }),
        cmd!("layer.stretchOutToTime", "Stretch Layer Out Point to Current Time", [], Some("Cmd+Alt+,"), "{layers?}", has_layers, |s, p| {
            let mut p = if p.is_object() { p.clone() } else { json!({}) };
            p["to"] = json!("out");
            time_stretch(s, &p)
        }),
        cmd!("layer.timeReverse", "Reverse Clip", ["Clip"], Some("Cmd+Alt+R"), "{layers?}", has_layers, |s, p| {
            let mut p = p.clone();
            p["op"] = json!("reverse");
            time_stretch(s, &p)
        }),
        cmd!("layer.enableTimeRemap", "Enable Time Remapping", ["Clip", "Speed"], Some("Cmd+Alt+T"), "{layers?, value?}", has_layers, enable_time_remap),
        cmd!("layer.freezeFrame", "Freeze Frame", ["Clip"], None, "{layers?}", has_layers, |s, p| freeze(s, p, false)),
        cmd!("layer.freezeOnLastFrame", "Hold Last Frame", ["Clip", "Speed"], None, "{layers?}", has_layers, |s, p| freeze(s, p, true)),
    ]
}

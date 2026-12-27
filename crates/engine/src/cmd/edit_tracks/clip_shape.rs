//! The clip commands: stretch, roll, title, hold, add layer, slip, ripple delete (split out of `commands/edit_tracks.rs`; a pure move).

use super::*;

use effectcraft_sequence_edit::{hold_edge, hold_picks, hold_plan};
pub use effectcraft_sequence_edit::{hold_refusal, holdable};

/// Rate stretch (Ctrl-drag an edge): `edge` moves by `delta` seconds and the clip's speed changes
/// so the same source fills the new length (the other edge's frame stays put). Ripple follows
/// an out-edge change.
pub(super) fn clip_stretch(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.stretch")?;
    let ids = targets(s, p, cid, "clip.stretch")?;
    // Not without a locked linked part (picture and sound went out of sync).
    if !b_p(p, "unlinked").unwrap_or(false) {
        refuse_locked_links(s.project.comp(cid).ok_or(EngineError::NoComp)?, &ids, "clip.stretch")?;
    }
    let out_edge = match str_p(p, "edge") {
        Some("in") => false,
        Some("out") => true,
        _ => return Err(bad("clip.stretch", "edge: in | out")),
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let frame = fr.frame_duration();
    let ripple = comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
    let mut d = fr.snap_nearest(tick_p(p, "delta").unwrap_or(Tick::ZERO));
    // Hollistic: `speed` (percent, the clip inspector's Speed field): the exact speed, and the
    // length that shows the same whole source frames at it. Worked out from the source frames
    // each time, so typing 70, 69, 73, then 100 brings the clip back to its own length (a length
    // change rounded to the frame made the speed 69.97 % and crept a frame every few edits).
    let speed = match f_p(p, "speed") {
        Some(v) if v.is_finite() && (1.0..=10_000.0).contains(&v) => Some(v),
        Some(v) => return Err(bad("clip.stretch", format!("speed {v} is out of range: 1 % to 10000 %"))),
        None => None,
    };
    if let Some(v) = speed {
        if !out_edge {
            return Err(bad("clip.stretch", "speed changes the out edge (edge: out)"));
        }
        let first = ids.iter().filter_map(|id| comp.layer(*id)).next().ok_or_else(|| bad("clip.stretch", "select a clip"))?;
        let len = first.out_point - first.in_point;
        let src = Tick((len.0 as f64 * 100.0 / first.stretch.abs().max(1e-6)).round() as i64);
        let sfd = match first.source.item().and_then(|i| s.project.item(i)).map(|i| &i.kind) {
            Some(ItemKind::Footage(f)) if f.kind != FootageKind::Still => f.frame_rate.frame_duration(),
            Some(ItemKind::Comp(c)) => c.frame_rate.frame_duration(),
            _ => frame,
        };
        let src = if sfd.0 > 0 { Tick((src.0 as f64 / sfd.0 as f64).round() as i64 * sfd.0) } else { src };
        let new_len = fr.snap_nearest(Tick((src.0 as f64 * 100.0 / v).round() as i64)).max(frame);
        d = new_len - len;
    }
    let asked = d;
    let set: HashSet<LayerId> = ids.iter().copied().collect();
    // Every clip keeps at least a frame, and at most 100× slower.
    for l in ids.iter().filter_map(|id| comp.layer(*id)) {
        let len = l.out_point - l.in_point;
        // And within the ±10 000 % the speed is clamped to below (past it the length
        // grew while the speed stayed).
        let k_max = (10_000.0 / l.stretch.abs().max(1e-6)).min(100.0);
        let hi = fr.snap(Tick((len.0 as f64 * k_max) as i64) - len).max(Tick::ZERO);
        let (mut dmin, mut dmax) = if out_edge { (frame - len, hi) } else { (Tick::ZERO - hi, len - frame) };
        // As a trim: an in edge stops at the start and at the clip before it (in
        // edges don't ripple), an out edge without ripple at the clip after it.
        if !out_edge {
            dmin = dmin.max(Tick::ZERO - l.in_point);
        }
        let ln = lanes(l);
        for o in comp.layers.iter().filter(|o| !set.contains(&o.id) && lanes(o).iter().any(|k| ln.contains(k))) {
            if out_edge && ripple == RippleMode::Off {
                if o.in_point >= l.out_point {
                    dmax = dmax.min(o.in_point - l.out_point);
                }
                if o.in_point > l.in_point && o.in_point < l.out_point {
                    dmax = dmax.min((o.out_point - l.out_point).max(Tick::ZERO));
                }
            }
            if !out_edge && o.out_point <= l.in_point {
                dmin = dmin.max(o.out_point - l.in_point);
            }
            if !out_edge && o.in_point < l.in_point && o.out_point > l.in_point {
                dmin = dmin.max(o.in_point + frame - l.in_point);
            }
        }
        d = d.clamp(dmin.min(Tick::ZERO), dmax.max(Tick::ZERO));
    }
    // The exact speed when the length it needs fits (a neighbour that stops it gives the speed
    // of the length there is).
    let exact = |old: f64, k: f64, d: Tick| match speed {
        Some(v) if d == asked => old.signum() * 10_000.0 / v,
        _ => old * k,
    };
    let d = s.edit("Rate Stretch", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            let apply = |c: &mut Comp, d: Tick| {
                let edited: Vec<Layer> = c.layers.iter().filter(|l| set.contains(&l.id)).cloned().collect();
                for l in c.layers.iter_mut().filter(|l| set.contains(&l.id)) {
                    let len = l.out_point - l.in_point;
                    let new_len = if out_edge { len + d } else { len - d };
                    if len <= Tick::ZERO || new_len <= Tick::ZERO {
                        continue;
                    }
                    let k = new_len.0 as f64 / len.0 as f64;
                    let old = l.stretch;
                    l.stretch = exact(old, k, d).clamp(-10_000.0, 10_000.0);
                    // The fixed edge shows the same source frame: start = fixed − (fixed − start)·k.
                    let fixed = if out_edge { l.in_point } else { l.out_point };
                    l.start_time = fixed - Tick(((fixed - l.start_time).0 as f64 * l.stretch / old) as i64);
                    if out_edge {
                        l.out_point = l.in_point + new_len;
                    } else {
                        l.in_point = l.out_point - new_len;
                    }
                }
                if out_edge && ripple != RippleMode::Off {
                    let edges: Vec<Edge> = edited.iter().map(|e| Edge { lanes: lanes(e), t0: e.out_point, after_in: e.in_point }).collect();
                    ripple_shift(c, ripple, &edges, d, &set);
                }
            };
            // A rippled stretch doesn't run a clip onto a locked clip (a drag stops).
            let d = clear_of_locked(c, d, drag_step(p), "clip.stretch", apply)?;
            apply(c, d);
            Ok(d)
        })
    })?;
    Ok(json!({"delta": secs(d)}))
}

/// Roll the edit point after `layers` (drag the seam between touching clips): their out points
/// and the in points of the clips that start there (on the same tracks) move together by
/// `delta` seconds, so nothing else moves.
pub(super) fn clip_roll(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.roll")?;
    let left = targets(s, p, cid, "clip.roll")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let frame = fr.frame_duration();
    let lefts: Vec<&Layer> = left.iter().filter_map(|id| comp.layer(*id)).collect();
    let cut = lefts.iter().map(|l| l.out_point).max().ok_or_else(|| bad("clip.roll", "select the clip before the edit point"))?;
    let lanes_l: Vec<(bool, u16)> = lefts.iter().flat_map(|l| lanes(l)).collect();
    let right: Vec<LayerId> = comp
        .layers
        .iter()
        .filter(|o| !left.contains(&o.id) && !o.switches.locked && o.in_point == cut && lanes(o).iter().any(|k| lanes_l.contains(k)))
        .map(|o| o.id)
        .collect();
    // Not without a locked linked part at the edit point, on either side (the picture
    // rolled, its locked sound didn't).
    let at_cut = |ids: &[LayerId], out: bool| {
        expand_links(comp, ids).iter().filter_map(|x| comp.layer(*x)).any(|l| l.switches.locked && if out { l.out_point == cut } else { l.in_point == cut })
    };
    if at_cut(&left, true) || at_cut(&right, false) {
        return Err(bad("clip.roll", "a linked clip is locked"));
    }
    let right: Vec<LayerId> =
        expand_links(comp, &right).into_iter().filter(|id| comp.layer(*id).is_some_and(|l| !l.switches.locked && l.in_point == cut)).collect();
    if right.is_empty() {
        return Err(bad("clip.roll", "no clip starts where this one ends on its tracks"));
    }
    let mut d = fr.snap_nearest(tick_p(p, "delta").unwrap_or(Tick::ZERO));
    for l in lefts.iter().filter(|l| l.out_point == cut) {
        let (_, hi) = frame_span(fr, &s.project, l);
        d = d.clamp((l.in_point + frame - cut).min(Tick::ZERO), (hi.max(cut) - cut).max(Tick::ZERO));
    }
    for l in right.iter().filter_map(|id| comp.layer(*id)) {
        let (lo, _) = frame_span(fr, &s.project, l);
        d = d.clamp((lo.min(cut) - cut).min(Tick::ZERO), (l.out_point - frame - cut).max(Tick::ZERO));
    }
    let d = s.edit("Roll Edit", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            let apply = |c: &mut Comp, d: Tick| {
                for l in c.layers.iter_mut() {
                    if left.contains(&l.id) && l.out_point == cut {
                        l.out_point += d;
                    } else if right.contains(&l.id) && l.in_point == cut {
                        l.in_point += d;
                    }
                }
            };
            // Nor over a locked clip at the edit point on another of its tracks.
            let d = clear_of_locked(c, d, drag_step(p), "clip.roll", apply)?;
            apply(c, d);
            Ok(d)
        })
    })?;
    Ok(json!({"delta": secs(d)}))
}

/// Edit ▸ Add Title: a text clip at the playhead on the first video track free there above the
/// clips under it, `duration` seconds long (default the still length of Settings ▸ Editing, 5 s).
pub(super) fn add_title(s: &mut Session, p: &Value) -> Result<Value> {
    // Hollistic: a ready-made style is several text and shape clips.
    if let Some(style) = str_p(p, "style") {
        return super::titles::add_styled_title(s, p, style);
    }
    let cid = seq_id(s, p, "clip.addTitle")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    // A title lasts Settings > Editing's still length, as a still does.
    let title_s = Tick::from_seconds_f64(s.prefs.editing.still_seconds(s.prefs.import.still_seconds));
    let dur = fr.snap_nearest(tick_p(p, "duration").unwrap_or(title_s)).max(fr.frame_duration());
    let lay = edit_sequence::layout(&s.project, comp);
    // A caption track is neither under the title nor a place for it.
    let captions = |lane: u16| comp.edit.as_ref().and_then(|e| e.video_tracks.get(lane as usize)).is_some_and(|tr| tr.captions.is_some());
    let busy = |lane: u16| {
        captions(lane)
            || lay
                .bars
                .iter()
                .any(|b| b.kind == BarKind::Video && b.lane == lane && comp.layer(b.layer).is_some_and(|l| l.in_point < t + dur && l.out_point > t))
    };
    let under = lay
        .bars
        .iter()
        .filter(|b| b.kind == BarKind::Video && !captions(b.lane) && comp.layer(b.layer).is_some_and(|l| l.in_point <= t && l.out_point > t))
        .map(|b| b.lane)
        .max();
    let mut lane = p.get("lane").and_then(Value::as_u64).map(|v| v.min(64) as u16).unwrap_or(under.map(|v| v.saturating_add(1)).unwrap_or(0));
    while busy(lane) && lane < 64 {
        lane += 1;
    }
    let text = str_p(p, "text").unwrap_or("Title").to_string();
    // The tracks before the text layer is made (the sequence sync may put it on a new one).
    let tracks0 = comp.edit.as_ref().map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    // A readable default: 120 px and a black 4 px stroke at 1080p (scaled to the
    // sequence), unless the caller gives its own `size` / `stroke` / `strokeWidth`.
    let k = f64::from(comp.height.max(1)) / 1080.0;
    let mut q = json!({"comp": cid.0, "text": text, "size": (120.0 * k).round(), "stroke": "#000000", "strokeWidth": (4.0 * k).round().max(1.0), "strokeOverFill": false});
    super::titles::apply_preset(p, comp, &mut q)?;
    for key in ["size", "stroke", "strokeWidth", "strokeOverFill", "justify", "box", "position", "fill"] {
        if let Some(v) = p.get(key) {
            q[key] = v.clone();
        }
    }
    let r = s.execute("layer.newText", q)?;
    let id = r["layer"].as_u64().map(LayerId).ok_or_else(|| bad("clip.addTitle", "no text layer made"))?;
    // One undo step with the new text layer.
    let key = format!("addTitle-{}", id.0);
    s.history.merge_key = Some(key.clone());
    let r = s.edit("Add Title", Some(&key), |proj, _| {
        with_seq_keep_length(proj, cid, true, |_, c, _| {
            let l = c.layer_mut(id).ok_or_else(|| bad("clip.addTitle", "no text layer"))?;
            l.start_time = t;
            l.in_point = t;
            l.out_point = t + dur;
            l.clip = Some(ClipMeta { video: Some(lane), ..ClipMeta::default() });
            edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
            Ok(())
        })
    });
    // Cleared on failure too (the next edit would have joined this undo step).
    s.history.merge_key = None;
    r?;
    let mut out = json!({"layer": id.0, "lane": lane});
    crate::cmd::captions::clear_titles::warn_clashes(s, cid, Some(id), &mut out);
    Ok(out)
}

/// Hold Last Frame (the clip menu's Time group): the clip's last picture is held
/// through Time Remap (the two keys `layer.freezeOnLastFrame` makes, in one edit and without its
/// "to the end of the comp") and the clip grows into the gap after it on its track: up to the next
/// clip, or `length` seconds (2 at the end of the track, where the sequence grows). With ripple on
/// and no gap it inserts `length` and the clips after it follow, as in a rippled trim. Sound is
/// not extended (the hold is silent): a joined clip's sound is detached first, in the same undo
/// step. Keeps an existing Time Remap curve up to the last frame.
pub(super) fn hold_last_frame(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "clip.holdLastFrame";
    let cid = seq_id(s, p, c)?;
    let (_, sel) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let fd = fr.frame_duration();
    let dflt = fr.snap_nearest(Tick::from_seconds_f64(2.0)).max(fd);
    let ripple = comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
    let want = match tick_p(p, "length") {
        Some(t) if t <= Tick::ZERO => return Err(bad(c, "length: seconds, more than 0")),
        Some(t) => Some(fr.snap_nearest(t).max(fd)),
        None => None,
    };
    let lay = edit_sequence::layout(&s.project, comp);
    let mut picks = hold_picks(&s.project, comp, &sel, want).map_err(|e| bad(c, e))?;
    // Later clips first: an earlier clip's ripple then carries the extended ones along.
    picks.sort_by_key(|l| std::cmp::Reverse(l.out_point));
    // What each clip shows at its last frame (honouring a Time Remap it already has).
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
    let order: Vec<(LayerId, f64)> = picks.iter().map(|l| (l.id, ectx.at(l.out_point - fd).source_time(l).seconds())).collect();
    let joined: Vec<u64> = picks.iter().filter(|l| lay.bar(l.id, BarKind::Audio).is_some()).map(|l| l.id.0).collect();
    // A joined clip's sound is detached first, in the same undo step as the hold.
    let key = (!joined.is_empty()).then(|| format!("holdLastFrame-{}", order.first().map(|o| o.0.0).unwrap_or(0)));
    if let Some(k) = &key {
        // Hollistic (Detach Audio makes independent clips): linked, so the held picture and its
        // sound stay in sync, as before.
        s.execute("clip.detachAudio", json!({"comp": cid.0, "layers": joined, "keepLink": true}))?;
        s.history.merge_key = Some(k.clone());
    }
    let r = s.edit("Hold Last Frame", key.as_deref(), |proj, st| {
        with_seq(proj, cid, true, |snap, c, next| {
            let set: HashSet<LayerId> = order.iter().map(|o| o.0).collect();
            let mut done = vec![];
            for (id, src) in &order {
                let lay = edit_sequence::layout(snap, c);
                let Some(l) = c.layer(*id) else { continue };
                let Ok((len, push)) = hold_plan(c, &lay, l, want, ripple, fd, dflt) else { continue };
                // Its sound's tracks ripple too, and its parts stay put.
                let (edge_lanes, mut parts) = hold_edge(c, l);
                parts.extend(set.iter().copied());
                let old_out = l.out_point;
                let (lin, lt) = (l.layer_time(l.in_point), l.layer_time(old_out - fd));
                let reversed = l.stretch < 0.0;
                let in_point = l.in_point;
                let Some(l) = c.layer_mut(*id) else { continue };
                l.out_point = old_out + len;
                let fresh = l.props.get("timeRemap").is_none();
                if fresh {
                    let mut ids = build::Ids(&mut *next);
                    let mut pr = ids.prop("timeRemap", "Time Remap", KV::Scalar(0.0)).with_ui(ParamUi::Number);
                    pr.ui = ParamUi::Number;
                    l.props.children.insert(0, Node::Prop(pr));
                }
                let Some(pr) = l.props.get_mut("timeRemap") else { continue };
                pr.value = KV::Scalar(*src);
                // Playing normally up to the last frame, then that frame holds. A reversed clip
                // runs down its layer time, so the keys' flat start is already the hold.
                let mut last = Keyframe::new(lt, KV::Scalar(*src));
                if !reversed {
                    last.out_interp = Interp::Hold;
                }
                if fresh {
                    pr.keys = vec![Keyframe::new(lin, KV::Scalar(lin.seconds()))];
                } else {
                    pr.keys.retain(|k| if reversed { k.time > lt } else { k.time < lt });
                }
                pr.keys.push(last);
                pr.keys.sort_by_key(|k| k.time);
                pr.keys.dedup_by_key(|k| k.time);
                if push > Tick::ZERO {
                    ripple_shift(c, ripple, &[Edge { lanes: edge_lanes, t0: old_out, after_in: in_point }], push, &parts);
                }
                done.push(*id);
            }
            if done.is_empty() {
                return Err(bad("clip.holdLastFrame", "no room after the clip"));
            }
            st.selected_layers = done.clone();
            Ok(done)
        })
    });
    // Cleared on failure too (the next edit would have joined this undo step).
    s.history.merge_key = None;
    let done = r?;
    Ok(json!({"layers": done.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

/// The empty-lane menu's New ▸ Solid / Shape Layer / Adjustment Layer: `layer.newSolid`
/// (`color`), `layer.newShape` (`shape`: rect by default) or `layer.newAdjustment`, placed as a clip
/// at `time` (default the playhead) for `duration` seconds (default the still length) on video track
/// `lane` (default the first one above the clips under it), overwriting or inserting by the ripple
/// mode as a dropped clip does. An adjustment layer goes through `clip.addAdjustment`'s placement
/// (`lane` when it is free there, else the first free track above the clips; nothing cut). One undo
/// step with the new layer, as `clip.addTitle`.
/// `null` (a Helper, named "Helper"), `camera` and `light` (`light`: its kind) go on the
/// FX lane over `time`..`time + duration`, cutting and pushing nothing.
pub(super) fn add_layer(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "clip.addLayer";
    let cid = seq_id(s, p, c)?;
    let (cmd, label) = match str_p(p, "kind") {
        Some("solid") => ("layer.newSolid", "Add Color Clip"),
        Some("shape") => ("layer.newShape", "Add Shape Layer"),
        Some("adjustment") => ("layer.newAdjustment", "Add Adjustment Layer"),
        // A Helper (Null), Camera or Light, on the FX lane (no track, nothing cut).
        Some("null") => ("layer.newNull", "Add Helper"),
        Some("camera") => ("layer.newCamera", "Add Camera"),
        Some("light") => ("layer.newLight", "Add Light"),
        _ => return Err(bad(c, "kind: solid | shape | adjustment | null | camera | light")),
    };
    let adjustment = cmd == "layer.newAdjustment";
    let fx = matches!(cmd, "layer.newNull" | "layer.newCamera" | "layer.newLight");
    if adjustment {
        // Adjustment clips — on a video track (this one when it is free there), never cutting a clip.
        let at = super::adjustment::Placement {
            time: Some(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))),
            duration: tick_p(p, "duration").filter(|d| *d > Tick::ZERO),
            lane: p.get("lane").and_then(Value::as_u64).map(|v| v.min(64) as u16),
            lane_is_hint: true,
        };
        return super::adjustment::add(s, cid, at, str_p(p, "name").unwrap_or(super::adjustment::DEFAULT_NAME), None);
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    let still = Tick::from_seconds_f64(s.prefs.editing.still_seconds(s.prefs.import.still_seconds));
    let dur = fr.snap_nearest(tick_p(p, "duration").unwrap_or(still)).max(fr.frame_duration());
    // `whole` (an empty track's New ▸ Solid): from the first clip's start
    // to the last clip's end; the time and length above while the sequence has no clips.
    let whole = edit_sequence::content_span(comp).filter(|(a, b)| b > a && b_p(p, "whole").unwrap_or(false));
    let (t, dur) = match whole {
        Some((a, b)) => (a, b - a),
        None => (t, dur),
    };
    // And goes under the clips without pushing them: with Ripple
    // on, an insert at the first clip's start moved every later clip by the whole sequence length.
    let ripple = if whole.is_some() || fx { RippleMode::Off } else { comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default() };
    let lane = match p.get("lane").and_then(Value::as_u64) {
        Some(v) => v.min(64) as u16,
        None => {
            let lay = edit_sequence::layout(&s.project, comp);
            let under = lay
                .bars
                .iter()
                .filter(|b| b.kind == BarKind::Video && comp.layer(b.layer).is_some_and(|l| l.in_point <= t && l.out_point > t))
                .map(|b| b.lane)
                .max();
            under.map(|v| v.saturating_add(1).min(64)).unwrap_or(0)
        }
    };
    if !adjustment && !fx {
        let edit = comp.edit.clone().unwrap_or_default();
        if let Some(name) = locked_track(&edit, false, Some(lane)) {
            return Err(bad(c, format!("the track {name} is locked")));
        }
        // The insert's refusals before the layer is made (refused inside the
        // placement edit, the new layer stayed behind at the start, in its own undo step).
        if ripple != RippleMode::Off {
            let mine = [(false, lane)];
            // Linked parts crossing it too (`insert_crossing`), as Insert.
            let (crossing, edge_lanes) = insert_crossing(comp, ripple, &mine, t);
            if inside_transition(comp, &crossing, t) {
                return Err(bad(c, "the insert point is inside a transition: choose a time before or after it"));
            }
            let mode = if ripple == RippleMode::All { RippleMode::All } else { RippleMode::Track };
            if let Some(name) = insert_hits_locked(comp, mode, &edge_lanes, t, dur) {
                return Err(bad(c, format!("the locked clip `{name}` is in the way: unlock it first")));
            }
            // Nor run a pushed linked part onto one, or leave one of a group behind.
            if let Some(why) = insert_refusal(comp, ripple, &mine, t, dur, &HashSet::new(), s.project.next_id) {
                return Err(bad(c, format!("{why}: unlock it first")));
            }
        } else if let Some(name) = lands_on_locked(comp, &[(vec![(false, lane)], t, t + dur)]) {
            // Nor an overwrite onto a locked clip (both stayed stacked).
            return Err(bad(c, format!("the locked clip `{name}` is in the way: unlock it first")));
        }
    }
    let mut q = json!({"comp": cid.0});
    if let Some(n) = str_p(p, "name") {
        q["name"] = json!(n);
    }
    match cmd {
        "layer.newSolid" => {
            // Black unless the caller names a colour (a background).
            q["color"] = p.get("color").cloned().unwrap_or_else(|| json!("#000000"));
        }
        "layer.newShape" => {
            q["kind"] = json!(str_p(p, "shape").unwrap_or("rect"));
            if let Some(v) = p.get("color") {
                q["fill"] = v.clone();
            }
        }
        "layer.newNull" => {
            q["name"] = json!(str_p(p, "name").unwrap_or("Helper"));
        }
        "layer.newLight" => {
            if let Some(k) = str_p(p, "light") {
                q["kind"] = json!(k);
            }
        }
        _ => {}
    }
    // The tracks before the layer is made (the sequence sync may put it on a new one).
    let tracks0 = s.project.comp(cid).and_then(|c| c.edit.as_ref()).map_or((0, 0), |e| (e.video_tracks.len(), e.audio_tracks.len()));
    let r = s.execute(cmd, q)?;
    let id = r["layer"].as_u64().map(LayerId).ok_or_else(|| bad(c, "no layer made"))?;
    // One undo step with the new layer.
    let key = format!("addLayer-{}", id.0);
    s.history.merge_key = Some(key.clone());
    let r = s.edit(label, Some(&key), |proj, st| {
        with_seq_keep_length(proj, cid, true, |_, c, next| {
            let i = c.layers.iter().position(|l| l.id == id).ok_or_else(|| bad("clip.addLayer", "no such layer"))?;
            let mut l = c.layers.remove(i);
            l.start_time = t;
            l.in_point = t;
            l.out_point = t + dur;
            // An adjustment layer is untracked: it sits at the top of the stack and affects every
            // clip under it, for its length.
            // A Helper, Camera or Light too (the FX lane).
            l.clip = (!adjustment && !fx).then(|| ClipMeta { video: Some(lane), ..ClipMeta::default() });
            if c.duration < l.out_point {
                if c.work_area.1 >= c.duration {
                    c.work_area.1 = l.out_point;
                }
                c.duration = l.out_point;
            }
            let mine = lanes(&l);
            let set = HashSet::from([id]);
            if mine.is_empty() {
                c.layers.insert(0, l);
            } else if ripple != RippleMode::Off {
                // Split what crosses the insert point on the track, push the rest.
                // Linked parts crossing it too (`insert_crossing`).
                let (crossing, edge_lanes) = insert_crossing(c, ripple, &mine, t);
                if inside_transition(c, &crossing, t) {
                    return Err(bad("clip.addLayer", "the insert point is inside a transition: choose a time before or after it"));
                }
                let mode = if ripple == RippleMode::All { RippleMode::All } else { RippleMode::Track };
                if let Some(name) = insert_hits_locked(c, mode, &edge_lanes, t, dur) {
                    return Err(bad("clip.addLayer", format!("the locked clip `{name}` is in the way: unlock it first")));
                }
                // Nor run a pushed linked part onto one, or leave one of a group behind.
                if let Some(why) = insert_refusal(c, ripple, &mine, t, dur, &set, *next) {
                    return Err(bad("clip.addLayer", format!("{why}: unlock it first")));
                }
                // And the linked parts after the insert point join the tails.
                insert_push(c, ripple, &mine, t, dur, &set, next);
                c.layers.insert(0, l);
            } else {
                c.layers.insert(0, l);
                resolve(c, &set, false, next);
            }
            edit_sequence::drop_new_empty_tracks(c, tracks0.0, tracks0.1);
            st.selected_layers = vec![id];
            st.selected_props.clear();
            st.selected_keys.clear();
            Ok(())
        })
    });
    // Cleared on failure too (the next edit would have joined this undo step).
    s.history.merge_key = None;
    r?;
    Ok(json!({"layer": id.0, "lane": if adjustment || fx { Value::Null } else { json!(lane) }}))
}

/// Slip (Alt-drag a clip): the source moves under `layers` (link-expanded unless
/// `unlinked`) by `delta` seconds, while their in and out points stay. Linked parts slip by the
/// same amount, the most every one of them allows (`layer.slip` stopped each at its own source
/// end, so picture and sound went out of sync), and nothing slips while one of them is locked.
pub(super) fn clip_slip(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.slip")?;
    let (_, sel) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = if b_p(p, "unlinked").unwrap_or(false) { sel } else { expand_links(comp, &sel) };
    let ls: Vec<&Layer> = ids.iter().filter_map(|id| comp.layer(*id)).collect();
    if ls.iter().any(|l| l.switches.locked) {
        return Err(bad("clip.slip", "a linked clip is locked"));
    }
    let mut d = comp.frame_rate.snap_nearest(tick_p(p, "delta").unwrap_or(Tick::ZERO));
    let mut slipped = vec![];
    for l in ls {
        // Stills, solids, text and time-remapped clips have no source span to slip through.
        // On the frame grid, a reversed clip's a frame later ([`frame_span`]).
        let (lo, hi) = frame_span(comp.frame_rate, &s.project, l);
        if lo == Tick::MIN || hi == Tick::MAX {
            continue;
        }
        // The source keeps covering in..out.
        d = d.max((l.out_point - hi).min(Tick::ZERO)).min((l.in_point - lo).max(Tick::ZERO));
        slipped.push(l.id);
    }
    if slipped.is_empty() {
        return Err(bad("clip.slip", "select a footage or precomp clip (without time remapping)"));
    }
    s.edit("Slip Edit", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            for l in c.layers.iter_mut().filter(|l| slipped.contains(&l.id)) {
                l.start_time += d;
            }
            Ok(())
        })
    })?;
    Ok(json!({"delta": secs(d)}))
}

/// Layer ▸ Time ▸ Time Stretch (the clip menu's Speed / Duration) in a sequence's Edit
/// view: a retimed clip overlapped the next clip. With ripple on, the clips after it follow its
/// new out point; with ripple off it stops at the clip after it. Its in point (held at the out
/// point or the playhead) stops at the clip before it and the start. `before`: each clip's in
/// and out point before the stretch.
///
/// Linked parts (a clip's detached sound, a group) are retimed together
/// (`time_stretch` stretches them too): their out points stop by the same amount and they
/// ripple once, so picture and sound stay in sync and later clips move once.
pub(in crate::cmd) fn fit_retimed(proj: &mut Project, cid: ItemId, before: &[(LayerId, Tick, Tick)]) -> Result<()> {
    fit_retimed_clips(proj, cid, before)?;
    grow_for_retimed(proj, cid, before)
}

/// A retimed clip that now ends later than before and past the sequence's end lengthens the
/// sequence (its work area too when it ran to the end), as a clip moved or trimmed past the end
/// does (`with_seq` only sees what changed inside it, and the retime came before). Never shortens.
fn grow_for_retimed(proj: &mut Project, cid: ItemId, before: &[(LayerId, Tick, Tick)]) -> Result<()> {
    let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
    let end = before.iter().filter_map(|&(id, _, out0)| c.layer(id).filter(|l| l.clip.is_some() && l.out_point > out0).map(|l| l.out_point)).max();
    if let Some(end) = end.filter(|e| *e > c.duration) {
        if c.work_area.1 >= c.duration {
            c.work_area.1 = end;
        }
        c.duration = end;
    }
    Ok(())
}

fn fit_retimed_clips(proj: &mut Project, cid: ItemId, before: &[(LayerId, Tick, Tick)]) -> Result<()> {
    with_seq(proj, cid, true, |_, c, _| {
        let ripple = c.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
        let frame = c.frame_rate.frame_duration();
        // The sequence before the retime, to find a clip it ran onto a locked clip.
        let mut orig = c.clone();
        for &(id, a, b) in before {
            if let Some(l) = orig.layer_mut(id) {
                (l.in_point, l.out_point) = (a, b);
            }
        }
        // One entry per link group (a clip without a link is its own group).
        let mut groups: Vec<Vec<(LayerId, Tick, Tick)>> = vec![];
        for b in before {
            let k = c.layer(b.0).and_then(link_of);
            match groups.iter_mut().find(|g| k.is_some() && g.first().and_then(|f| c.layer(f.0)).and_then(link_of) == k) {
                Some(g) => g.push(*b),
                None => groups.push(vec![*b]),
            }
        }
        // Later groups first: an earlier group's ripple then carries them along.
        groups.sort_by_key(|g| std::cmp::Reverse(g.iter().map(|b| b.1).min().unwrap_or(Tick::ZERO)));
        // And once more with nothing locked (only with a locked clip in the sequence),
        // to find a locked part of a group the ripple leaves behind.
        let mut free = c.layers.iter().any(|l| l.switches.locked).then(|| unlocked(c));
        for c in std::iter::once(&mut *c).chain(free.as_mut()) {
            for g in &groups {
                let ids: HashSet<LayerId> = g.iter().map(|b| b.0).collect();
                // Each member's room: its in point stops at the clip before it and the start; with
                // ripple off its out point at the clip after it. The group takes the least room.
                let mut cut = Tick::ZERO;
                let mut ins: Vec<(LayerId, Tick)> = vec![];
                for &(id, in0, out0) in g {
                    let Some(l) = c.layer(id).filter(|l| l.clip.is_some()) else { continue };
                    let ln = lanes(l);
                    let others: Vec<&Layer> = c.layers.iter().filter(|o| !ids.contains(&o.id) && lanes(o).iter().any(|k| ln.contains(k))).collect();
                    let floor = others.iter().filter(|o| o.out_point <= in0).map(|o| o.out_point).fold(Tick::ZERO, Tick::max);
                    let new_in = l.in_point.max(floor.min(in0));
                    let mut out = l.out_point;
                    if ripple == RippleMode::Off {
                        for o in &others {
                            if o.in_point >= out0 {
                                out = out.min(o.in_point.max(out0));
                            } else if o.in_point > in0 && o.in_point < out0 {
                                // The clip crossfading with its tail: the tail stays inside it.
                                out = out.min(o.out_point.max(out0));
                            }
                        }
                    }
                    cut = cut.min(out.max(new_in + frame) - l.out_point);
                    ins.push((id, new_in));
                }
                let mut change = None;
                let mut edges = vec![];
                for (id, new_in) in ins {
                    let Some(&(_, in0, out0)) = g.iter().find(|b| b.0 == id) else { continue };
                    let Some(m) = c.layer_mut(id) else { continue };
                    m.in_point = new_in;
                    m.out_point = (m.out_point + cut).max(new_in + frame);
                    change.get_or_insert(m.out_point - out0);
                    edges.push(Edge { lanes: lanes(m), t0: out0, after_in: in0 });
                }
                if let Some(d) = change.filter(|d| ripple != RippleMode::Off && *d != Tick::ZERO) {
                    ripple_shift(c, ripple, &edges, d, &ids);
                }
            }
        }
        // A longer clip with ripple on doesn't run itself, or the clips it pushes,
        // onto a locked clip (it stays put): refused.
        if let Some((name, _)) = locked_hit(&orig, c) {
            return Err(bad("layer.timeStretch", format!("the locked clip `{name}` is in the way: unlock it first")));
        }
        // Nor leave a locked part of a pushed clip's group behind.
        if let Some(name) = free.and_then(|u| left_behind(&orig, c, || u)) {
            return Err(left_behind_error("layer.timeStretch", &name));
        }
        Ok(())
    })
}

pub(super) fn ripple_delete(s: &mut Session, p: &Value) -> Result<Value> {
    let mut p = p.clone();
    if let Some(o) = p.as_object_mut() {
        o.insert("ripple".into(), json!(true));
    } else {
        p = json!({"ripple": true});
    }
    clip_delete(s, &p)
}

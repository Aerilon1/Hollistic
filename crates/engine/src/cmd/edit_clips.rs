//! Edit-mode clip commands beyond the gestures: trims to the playhead, nudges, copy /
//! paste / duplicate onto the tracks at the playhead, Close All Gaps, Mark Clip, the work area
//! lift / extract of a sequence, and the group retime behind Speed / Duration.
//!
//! They work on a sequence's clips the way `edit_tracks` does (link-aware, locked clips and
//! tracks left alone, ripple per the sequence's mode) and reuse its helpers.

use std::collections::{HashMap, HashSet};

use effectcraft_project::edit_sequence::{self, ClipMeta, RippleMode};
use effectcraft_project::{Comp, ItemId, Layer, LayerId};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::edit_tracks::{
    audio_p, cuts_transition, drag_step, expand_links, frame_span, in_edit_view, insert_crossing, insert_hits_locked, insert_push, insert_refusal,
    inside_transition, lands_on_locked, lanes, link_of, locked_track, merge, relink_tails, resolve, ripple_close, secs, seq_id, split_at, subtract, tick_p,
    with_seq,
};
use super::{CommandSpec, b_p, bad, layers_p, str_p};
use crate::{EngineError, Result, Session, cmd};

fn has_clips(s: &Session) -> std::result::Result<(), String> {
    super::edit_tracks::has_clips(s)
}

fn edge_p(p: &Value, cmd: &str) -> Result<bool> {
    match str_p(p, "edge") {
        Some("in") => Ok(false),
        Some("out") => Ok(true),
        _ => Err(bad(cmd, "edge: in | out")),
    }
}

// ---------------------------------------------------------------- trim to the playhead

/// `[` / `]` (Alt too) in Edit view: the selected clips' in (or out) point trimmed to `time`
/// (default the playhead), or every unlocked clip under it when none is selected. A clip's linked
/// parts trim by the same amount (`clip.trim`); the sequence's ripple mode applies, `ripple: true`
/// ripples anyway (Shift+[ / Shift+]). Clips the playhead isn't over are left alone.
fn trim_to_time(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.trimToTime";
    let cid = seq_id(s, p, CMD)?;
    let out_edge = edge_p(p, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let t = comp.frame_rate.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid)));
    let (_, sel) = layers_p(s, p)?;
    let unlinked = b_p(p, "unlinked").unwrap_or(false);
    let under = |l: &Layer| l.in_point < t && l.out_point > t && !l.switches.locked;
    let picked: Vec<LayerId> = if sel.is_empty() {
        comp.layers.iter().filter(|l| l.clip.is_some() && under(l)).map(|l| l.id).collect()
    } else {
        sel.into_iter().filter(|id| comp.layer(*id).is_some_and(under)).collect()
    };
    if picked.is_empty() {
        return Err(bad(CMD, "the playhead isn't over a selected clip"));
    }
    // One trim per link group, measured from the picked clip under the playhead.
    let mut groups: Vec<(Tick, LayerId, Vec<LayerId>)> = vec![];
    let mut seen: HashSet<LayerId> = HashSet::new();
    for id in picked {
        if seen.contains(&id) {
            continue;
        }
        let members = if unlinked { vec![id] } else { expand_links(comp, &[id]) };
        // Not while a linked part is locked (the rest trimmed without it, out of sync).
        if members.iter().any(|m| comp.layer(*m).is_some_and(|l| l.switches.locked)) {
            return Err(bad(CMD, "a linked clip is locked"));
        }
        seen.extend(members.iter().copied());
        let Some(l) = comp.layer(id) else { continue };
        groups.push((if out_edge { l.out_point } else { l.in_point }, id, members));
    }
    // Later clips first: an earlier clip's ripple then carries the trimmed later ones along.
    groups.sort_by_key(|g| std::cmp::Reverse(g.0));
    let ripple = b_p(p, "ripple");
    let label = if ripple == Some(true) { "Ripple Trim to Playhead" } else { "Trim to Playhead" };
    let n = groups.len();
    super::app_more::grouped(s, label, |s| {
        for (_, id, members) in groups {
            let Some(l) = s.project.comp(cid).and_then(|c| c.layer(id)) else { continue };
            let d = t - if out_edge { l.out_point } else { l.in_point };
            if d == Tick::ZERO {
                continue;
            }
            let mut q = json!({"comp": cid.0, "layers": members.iter().map(|m| m.0).collect::<Vec<_>>(), "edge": if out_edge { "out" } else { "in" }, "delta": secs(d), "unlinked": true});
            if let Some(r) = ripple {
                q["ripple"] = json!(r);
            }
            s.execute("clip.trim", q)?;
        }
        Ok(json!({"trimmed": n}))
    })
}

fn ripple_trim(s: &mut Session, p: &Value, edge: &str) -> Result<Value> {
    let mut q = if p.is_object() { p.clone() } else { json!({}) };
    q["edge"] = json!(edge);
    q["ripple"] = json!(true);
    trim_to_time(s, &q)
}

// ---------------------------------------------------------------- nudge

/// Alt+Left / Right in Edit view: the selected clips (and their linked parts) move `frames`
/// frames (negative = earlier). Like a move's drop, they overwrite what they land on; a frame's
/// overlap doesn't make a crossfade.
fn nudge(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.nudge")?;
    let n = p.get("frames").and_then(Value::as_i64).unwrap_or(1);
    let fd = s.project.comp(cid).ok_or(EngineError::NoComp)?.frame_duration();
    let mut q = json!({"comp": cid.0, "delta": secs(Tick(fd.0.saturating_mul(n))), "resolve": true, "autoCrossfade": false});
    for k in ["layers", "layer", "unlinked"] {
        if let Some(v) = p.get(k) {
            q[k] = v.clone();
        }
    }
    s.execute("clip.move", q)
}

// ---------------------------------------------------------------- copy / paste / duplicate

/// The selected clips with their linked parts (`unlinked`: without).
fn picked_clips(s: &Session, p: &Value, cmd: &str) -> Result<(ItemId, Vec<LayerId>)> {
    let cid = seq_id(s, p, cmd)?;
    let (_, sel) = layers_p(s, p)?;
    if sel.is_empty() {
        return Err(bad(cmd, "select a clip first"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    Ok((cid, if b_p(p, "unlinked").unwrap_or(false) { sel } else { expand_links(comp, &sel) }))
}

/// Edit ▸ Copy in Edit view: the selected clips and their linked parts.
fn copy(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, ids) = picked_clips(s, p, "clip.copy")?;
    s.execute("edit.copy", json!({"comp": cid.0, "layers": ids.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

/// Edit ▸ Cut in Edit view: copied, then deleted (closing the gap when ripple is on).
fn cut(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, ids) = picked_clips(s, p, "clip.cut")?;
    // A locked clip (or linked part) can't be deleted: refused before the clipboard
    // changes (it was filled, then the delete failed or left the locked part behind).
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if ids.iter().any(|id| comp.layer(*id).is_some_and(|l| l.switches.locked)) {
        return Err(bad("clip.cut", "a clip (or a linked part) is locked"));
    }
    let layers: Vec<u64> = ids.iter().map(|l| l.0).collect();
    s.execute("edit.copy", json!({"comp": cid.0, "layers": layers}))?;
    s.execute("clip.delete", json!({"comp": cid.0, "layers": layers, "unlinked": true}))
}

/// Edit ▸ Paste in Edit view (Paste Insert: `mode: insert`): the copied clips at `time` (default
/// the playhead), keeping their spacing and tracks; `lane` (+ `audio`) moves them so their
/// lowest track of that kind lands on it (the clip menu passes the track it was opened on).
fn paste(s: &mut Session, p: &Value) -> Result<Value> {
    let clip = s.state.clipboard.clone();
    if clip.is_empty() || s.state.clip_is_keys {
        return Err(bad("clip.paste", "no clips on the clipboard (Copy clips first)"));
    }
    let t = s.time_of(seq_id(s, p, "clip.paste")?); // The target sequence's time
    place(s, p, (*clip).clone(), t, "clip.paste", "Paste")
}

fn paste_insert(s: &mut Session, p: &Value) -> Result<Value> {
    let mut q = if p.is_object() { p.clone() } else { json!({}) };
    q["mode"] = json!("insert");
    paste(s, &q)
}

/// Edit ▸ Duplicate in Edit view: copies of the selected clips (and their linked parts) at the
/// playhead on their own tracks, overwriting what is there; with the playhead over them, right
/// after them. The clipboard is left alone.
fn duplicate(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, ids) = picked_clips(s, p, "clip.duplicate")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layers: Vec<Layer> = comp.layers.iter().filter(|l| ids.contains(&l.id) && l.clip.is_some()).cloned().collect();
    let (a, b) = (layers.iter().map(|l| l.in_point).min().unwrap_or(Tick::ZERO), layers.iter().map(|l| l.out_point).max().unwrap_or(Tick::ZERO));
    let now = comp.frame_rate.snap_nearest(s.time_of(cid));
    let t = if now >= a && now < b { b } else { now };
    let mut q = if p.is_object() { p.clone() } else { json!({}) };
    if let Some(o) = q.as_object_mut() {
        o.remove("layers");
        o.remove("layer");
    }
    q["comp"] = json!(cid.0);
    place(s, &q, layers, t, "clip.duplicate", "Duplicate")
}

/// Put copies of `layers` into the sequence at `time` (param, else `default`): overwrite, or
/// `mode: insert` (clips crossing that time split and later clips on the tracks involved, or
/// every track with ripple All, move right by the copies' span).
fn place(s: &mut Session, p: &Value, layers: Vec<Layer>, default: Tick, cmd: &str, label: &str) -> Result<Value> {
    let cid = seq_id(s, p, cmd)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let t = fr.snap_nearest(tick_p(p, "time").unwrap_or(default)).max(Tick::ZERO);
    let insert = match str_p(p, "mode") {
        None | Some("overwrite") => false,
        Some("insert") => true,
        Some(_) => return Err(bad(cmd, "mode: insert | overwrite")),
    };
    let edit = comp.edit.clone().unwrap_or_default();
    let ripple = edit.ripple;
    let first = layers.iter().map(|l| l.in_point).min().ok_or_else(|| bad(cmd, "no clips to place"))?;
    let offset = t - first;
    // Tracks: the copies keep theirs, or move so their lowest one of the asked kind is `lane`.
    let lane = p.get("lane").and_then(Value::as_u64).map(|v| v.min(64) as i64);
    let audio = audio_p(p);
    let low = |audio: bool| layers.iter().filter_map(|l| l.clip.as_ref()?.lane(audio)).map(i64::from).min();
    let shift = match lane {
        Some(v) => low(audio).or(low(!audio)).map(|lo| v - lo).unwrap_or(0),
        None => 0,
    };
    let lanes_ok: Vec<(Option<u16>, Option<u16>)> = layers
        .iter()
        .map(|l| {
            let m = l.clip.clone().unwrap_or_default();
            let mv = |v: Option<u16>| v.map(|v| (i64::from(v) + shift).clamp(0, 64) as u16);
            (mv(m.video), mv(m.audio))
        })
        .collect();
    for (v, a) in &lanes_ok {
        if let Some(t) = locked_track(&edit, false, *v).or_else(|| locked_track(&edit, true, *a)) {
            return Err(bad(cmd, format!("the track {t} is locked")));
        }
    }
    let span = layers.iter().map(|l| l.out_point).max().unwrap_or(first) - first;
    let target_lane = lane.unwrap_or(0) as u16;
    let ids = s.edit(label, None, |proj, st| {
        with_seq(proj, cid, true, |snap, c, next| {
            let mut copies = vec![];
            let mut map = vec![];
            // The copies are linked among themselves, not to the originals.
            let mut fresh: HashMap<u64, u64> = HashMap::new();
            for (mut l, (v, a)) in layers.into_iter().zip(lanes_ok) {
                let original = l.id;
                super::edit::reid(&mut l, next);
                l.start_time += offset;
                l.in_point += offset;
                l.out_point += offset;
                l.switches.locked = false;
                match l.clip.as_mut() {
                    Some(m) => {
                        m.video = v;
                        m.audio = a;
                    }
                    // A layer copied in Layer view: on the tracks a drop there would use.
                    None => {
                        let (v, a) = edit_sequence::lanes_for(snap, &l, target_lane);
                        // These tracks are known only now: not onto a locked one
                        // (the copies landed on its clips and locked).
                        if let Some(t) = locked_track(&edit, false, v).or_else(|| locked_track(&edit, true, a)) {
                            return Err(bad(cmd, format!("the track {t} is locked")));
                        }
                        l.clip = Some(ClipMeta { video: v, audio: a, ..ClipMeta::default() });
                    }
                }
                if let Some(m) = l.clip.as_mut()
                    && let Some(k) = m.link
                {
                    m.link = Some(*fresh.entry(k).or_insert_with(|| {
                        *next += 1;
                        *next - 1
                    }));
                }
                map.push((original, l.id));
                copies.push(l);
            }
            let mine: Vec<(bool, u16)> = copies.iter().flat_map(lanes).collect();
            if insert {
                // Linked parts crossing the playhead split too (`insert_crossing`).
                let (crossing, edge_lanes) = insert_crossing(c, ripple, &mine, t);
                if inside_transition(c, &crossing, t) {
                    return Err(bad(cmd, "the playhead is inside a transition: paste before or after it"));
                }
                let mode = if ripple == RippleMode::All { RippleMode::All } else { RippleMode::Track };
                // Not onto a locked clip (it stays while the rest moves).
                if let Some(name) = insert_hits_locked(c, mode, &edge_lanes, t, span) {
                    return Err(bad(cmd, format!("the locked clip `{name}` is in the way: unlock it, or paste without inserting")));
                }
                // Nor run a pushed linked part onto one, or leave one of a group behind.
                if let Some(why) = insert_refusal(c, ripple, &mine, t, span, &HashSet::new(), *next) {
                    return Err(bad(cmd, format!("{why}: unlock it, or paste without inserting")));
                }
                // And the linked parts after the insert point join the tails.
                insert_push(c, ripple, &mine, t, span, &HashSet::new(), next);
            } else {
                // An overwrite neither (the copies stayed stacked on the locked clip).
                let spans: Vec<_> = copies.iter().map(|l| (lanes(l), l.in_point, l.out_point)).collect();
                if let Some(name) = lands_on_locked(c, &spans) {
                    return Err(bad(cmd, format!("the locked clip `{name}` is in the way: unlock it, or paste somewhere else")));
                }
            }
            let ids: Vec<LayerId> = copies.iter().map(|l| l.id).collect();
            for l in copies.into_iter().rev() {
                c.layers.insert(0, l);
            }
            super::edit::relink_copies(c, &map);
            if !insert {
                resolve(c, &ids.iter().copied().collect(), false, next);
            }
            let alive: Vec<LayerId> = c.layers.iter().map(|l| l.id).collect();
            st.selected_layers = ids.iter().copied().filter(|l| alive.contains(l)).collect();
            st.selected_props.clear();
            st.selected_keys.clear();
            Ok(ids)
        })
    })?;
    Ok(json!({"layers": ids.iter().map(|l| l.0).collect::<Vec<_>>(), "time": secs(t)}))
}

// ---------------------------------------------------------------- gaps

/// The gaps on each track from the start to its last clip.
fn gaps(c: &Comp) -> HashMap<(bool, u16), Vec<(Tick, Tick)>> {
    let mut by_lane: HashMap<(bool, u16), Vec<(Tick, Tick)>> = HashMap::new();
    for l in &c.layers {
        for k in lanes(l) {
            by_lane.entry(k).or_default().push((l.in_point, l.out_point));
        }
    }
    by_lane
        .into_iter()
        .map(|(k, spans)| {
            let spans = merge(spans);
            let end = spans.last().map(|s| s.1).unwrap_or(Tick::ZERO);
            (k, subtract(&[(Tick::ZERO, end)], &spans))
        })
        .collect()
}

/// Composition ▸ Sequence ▸ Close All Gaps: every gap before a track's last clip closes (on one
/// track with `lane` + `audio`: its clips and their linked parts move, nothing else). Clips move
/// left along their tracks; a joined or linked clip moves as far as all its tracks allow, so
/// picture and sound stay in sync.
fn close_gaps(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.closeGaps")?;
    let only = p.get("lane").and_then(Value::as_u64).map(|v| (audio_p(p), v.min(64) as u16));
    let before = s.project.clone();
    s.edit("Close All Gaps", None, |proj, _| {
        with_seq(proj, cid, true, |_, c, _| {
            let skip: HashSet<LayerId> = match only {
                None => HashSet::new(),
                Some(k) => {
                    let on: Vec<LayerId> = c.layers.iter().filter(|l| lanes(l).contains(&k)).map(|l| l.id).collect();
                    let keep = expand_links(c, &on);
                    c.layers.iter().map(|l| l.id).filter(|id| !keep.contains(id)).collect()
                }
            };
            // Each pass closes what every track allows; a clip held back by a linked part's
            // track can close more once that one did.
            for _ in 0..16 {
                let cuts = gaps(c);
                if cuts.values().all(Vec::is_empty) {
                    break;
                }
                let before: Vec<Tick> = c.layers.iter().map(|l| l.in_point).collect();
                ripple_close(c, RippleMode::Track, &cuts, &skip);
                if c.layers.iter().map(|l| l.in_point).eq(before) {
                    break;
                }
            }
            Ok(())
        })
    })?;
    if std::sync::Arc::ptr_eq(&before, &s.project) {
        return Err(bad("clip.closeGaps", "no gap can close (none, or linked clips hold them)"));
    }
    Ok(Value::Null)
}

// ---------------------------------------------------------------- work area

/// Mark Clip: the work area spans the selected clips.
fn mark_clip(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.markClip")?;
    let (_, sel) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ls: Vec<&Layer> = sel.iter().filter_map(|id| comp.layer(*id)).collect();
    let a = ls.iter().map(|l| l.in_point).min().ok_or_else(|| bad("clip.markClip", "select a clip first"))?.max(Tick::ZERO);
    let b = ls.iter().map(|l| l.out_point).max().unwrap_or(a).min(comp.duration).max(a + comp.frame_duration());
    s.edit("Mark Clip", None, |proj, _| {
        let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        c.work_area = (a, b.min(c.duration.max(a + c.frame_duration())));
        Ok(())
    })?;
    Ok(json!({"workArea": [secs(a), secs(b)]}))
}

/// Edit ▸ Lift / Extract Work Area on a sequence in Edit view: the selected clips (with their
/// linked parts; every unlocked clip when none is selected) are split at the work area's ends
/// like Split does, the pieces inside go, and Extract closes the gap (on their tracks; on every
/// track, markers too, when nothing is selected).
pub(super) fn work_area_cut(s: &mut Session, p: &Value, extract: bool) -> Result<Value> {
    let cmd = if extract { "edit.extractWorkArea" } else { "edit.liftWorkArea" };
    let cid = seq_id(s, p, cmd)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (a, b) = comp.work_area;
    let (_, sel) = layers_p(s, p)?;
    // A selected bus (the FX button / mixer slot selects it) is no clip.
    let sel: Vec<LayerId> = sel.into_iter().filter(|id| comp.layer(*id).is_some_and(|l| !edit_sequence::is_bus(l))).collect();
    let ids: Vec<LayerId> = if sel.is_empty() { comp.layers.iter().map(|l| l.id).collect() } else { expand_links(comp, &sel) };
    // Never a bus (split, or removed as "inside" a work area covering it).
    let ids: Vec<LayerId> = ids
        .into_iter()
        .filter(|id| comp.layer(*id).is_some_and(|l| !l.switches.locked && !edit_sequence::is_bus(l) && l.in_point < b && l.out_point > a))
        .collect();
    if ids.is_empty() {
        return Err(bad(cmd, "no unlocked clip in the work area"));
    }
    // As the other clip edits do: a linked part that is locked can't be
    // cut, so cutting the rest would take the pair out of sync. (A locked part elsewhere in a long
    // group isn't in the work area: it holds nothing back here.)
    if expand_links(comp, &ids).iter().any(|id| comp.layer(*id).is_some_and(|l| l.switches.locked && l.in_point < b && l.out_point > a)) {
        return Err(bad(cmd, "a linked clip is locked"));
    }
    if cuts_transition(comp, &ids, a, false) || inside_transition(comp, &ids, b) {
        return Err(bad(cmd, "the work area starts or ends inside a transition"));
    }
    let mode = if sel.is_empty() { RippleMode::All } else { RippleMode::Track };
    s.edit(if extract { "Extract Range" } else { "Lift Range" }, None, |proj, st| {
        with_seq(proj, cid, true, |_, c, next| {
            let mut all = ids.clone();
            all.extend(split_at(c, &ids, a, next));
            let tails = split_at(c, &all, b, next);
            // The pieces after the work area are linked among themselves now (the sync would
            // do it after the edit, but the gap closes here and a group's head held it back).
            relink_tails(c, &tails, next);
            all.extend(tails);
            let inside: Vec<LayerId> = c.layers.iter().filter(|l| all.contains(&l.id) && l.in_point >= a && l.out_point <= b).map(|l| l.id).collect();
            let mut cuts: HashMap<(bool, u16), Vec<(Tick, Tick)>> = HashMap::new();
            for l in c.layers.iter().filter(|l| inside.contains(&l.id)) {
                for k in lanes(l) {
                    cuts.entry(k).or_default().push((l.in_point, l.out_point));
                }
            }
            c.layers.retain(|l| !inside.contains(&l.id));
            if extract {
                // A gap another clip still covers on the track isn't a gap.
                for ((audio, lane), spans) in cuts.iter_mut() {
                    let covered: Vec<(Tick, Tick)> =
                        merge(c.layers.iter().filter(|l| lanes(l).contains(&(*audio, *lane))).map(|l| (l.in_point, l.out_point)).collect());
                    *spans = subtract(&merge(spans.clone()), &covered);
                }
                ripple_close(c, mode, &cuts, &HashSet::new());
            }
            st.selected_layers.retain(|l| !inside.contains(l));
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

// ---------------------------------------------------------------- Speed / Duration

/// `time_stretch` in Edit view: `ids` with their linked parts (unlocked), and for each part of a
/// group the time it is held at (the group's in point, out point or `cti`, for `hold` in | out |
/// current), the selected clip's length (a Duration applies its speed change to the group) and the
/// selected clip's id.
pub(super) fn retime_group(s: &Session, cid: ItemId, ids: &[LayerId], hold: &str, cti: Tick) -> (Vec<LayerId>, HashMap<LayerId, (Tick, f64, LayerId)>) {
    let Some(comp) = s.project.comp(cid) else { return (ids.to_vec(), HashMap::new()) };
    let mut out: Vec<LayerId> = ids.to_vec();
    let mut held: HashMap<LayerId, (Tick, f64, LayerId)> = HashMap::new();
    for id in ids {
        if held.contains_key(id) {
            continue;
        }
        let Some(l) = comp.layer(*id) else { continue };
        if link_of(l).is_none() {
            continue;
        }
        let group: Vec<&Layer> = expand_links(comp, &[*id]).into_iter().filter_map(|m| comp.layer(m)).filter(|m| m.id == *id || !m.switches.locked).collect();
        let h = match hold {
            "current" => cti,
            "out" => group.iter().map(|m| m.out_point).max().unwrap_or(l.out_point),
            _ => group.iter().map(|m| m.in_point).min().unwrap_or(l.in_point),
        };
        let span = (l.out_point - l.in_point).seconds();
        for m in group {
            held.insert(m.id, (h, span, *id));
            if !out.contains(&m.id) {
                out.push(m.id);
            }
        }
    }
    (out, held)
}

// ---------------------------------------------------------------- A3: slide, replace, shuttle

/// Slide (Ctrl+Alt-drag a clip): the selected clips (and their linked parts) move by
/// `delta` seconds while the clips before and after them on their tracks are trimmed to follow
/// (the one before ends later, the one after starts later), so nothing else on the tracks moves
/// and the clips keep their own source frames. A side without a touching clip opens or closes the
/// gap there, up to the next clip. Neighbours stop at their source ends and keep a frame; their
/// linked parts at the same edit point trim with them. Nothing slides while a linked part or a
/// neighbour is locked.
fn slide(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.slide";
    let cid = seq_id(s, p, CMD)?;
    let (_, sel) = layers_p(s, p)?;
    if sel.is_empty() {
        return Err(bad(CMD, "select a clip first"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = if b_p(p, "unlinked").unwrap_or(false) { sel } else { expand_links(comp, &sel) };
    let ms: Vec<&Layer> = ids.iter().filter_map(|id| comp.layer(*id)).filter(|l| l.clip.is_some()).collect();
    if ms.is_empty() {
        return Err(bad(CMD, "select a clip on the tracks"));
    }
    if ms.iter().any(|l| l.switches.locked) {
        return Err(bad(CMD, "a linked clip is locked"));
    }
    let set: HashSet<LayerId> = ms.iter().map(|l| l.id).collect();
    let frame = comp.frame_rate.frame_duration();
    let mut d = comp.frame_rate.snap_nearest(tick_p(p, "delta").unwrap_or(Tick::ZERO));
    // Hollistic: what stopped the slide, so a slide that can't move says why (it answered ok and
    // did nothing, typically between clips that use all of their footage).
    let asked = d;
    let mut why = String::new();
    let mut to = |d: &mut Tick, limit: &dyn Fn(Tick) -> Tick, reason: &dyn Fn() -> String| {
        let new = limit(*d);
        if new != *d {
            *d = new;
            why = reason();
        }
    };
    let (mut lefts, mut rights): (HashSet<LayerId>, HashSet<LayerId>) = (HashSet::new(), HashSet::new());
    let locked = || bad(CMD, "the clip next to it is locked");
    for m in &ms {
        to(&mut d, &|d: Tick| d.max(Tick::ZERO - m.in_point), &|| "it is at the start of the sequence".into());
        for k in lanes(m) {
            let on: Vec<&Layer> = comp.layers.iter().filter(|o| !set.contains(&o.id) && lanes(o).contains(&k)).collect();
            // Before: the clip ending at its in point (or inside its head, through a transition).
            let before: Vec<&Layer> =
                on.iter().copied().filter(|o| o.in_point < m.in_point && o.out_point >= m.in_point && o.out_point < m.out_point).collect();
            let after: Vec<&Layer> = on.iter().copied().filter(|o| o.in_point > m.in_point && o.in_point <= m.out_point && o.out_point > m.out_point).collect();
            if before.is_empty() {
                let floor = on.iter().map(|o| o.out_point).filter(|e| *e <= m.in_point).fold(Tick::ZERO, Tick::max);
                to(&mut d, &|d: Tick| d.max((floor - m.in_point).min(Tick::ZERO)), &|| "the clip before it is in the way".into());
            }
            for o in before {
                if o.switches.locked {
                    return Err(locked());
                }
                lefts.insert(o.id);
            }
            if after.is_empty()
                && let Some(ceil) = on.iter().map(|o| o.in_point).filter(|i| *i >= m.out_point).min()
            {
                to(&mut d, &|d: Tick| d.min((ceil - m.out_point).max(Tick::ZERO)), &|| "the clip after it is in the way".into());
            }
            for o in after {
                if o.switches.locked {
                    return Err(locked());
                }
                rights.insert(o.id);
            }
        }
    }
    // The neighbours' linked parts at the same edit point trim with them.
    let grow = |side: &HashSet<LayerId>, out: bool| -> Result<HashSet<LayerId>> {
        let mut all = side.clone();
        for id in side {
            let Some(o) = comp.layer(*id) else { continue };
            let at = if out { o.out_point } else { o.in_point };
            for x in expand_links(comp, &[*id]).into_iter().filter(|x| !set.contains(x)).filter_map(|x| comp.layer(x)) {
                if (if out { x.out_point } else { x.in_point }) == at {
                    if x.switches.locked {
                        return Err(locked());
                    }
                    all.insert(x.id);
                }
            }
        }
        Ok(all)
    };
    let lefts = grow(&lefts, true)?;
    let rights = grow(&rights, false)?;
    // A clip between two slid clips would have to trim on both sides at once.
    if rights.iter().any(|id| lefts.contains(id)) {
        return Err(bad(CMD, "a clip between the slid clips would trim on both sides: select it too"));
    }
    let fixed = |id: &LayerId| !set.contains(id) && !lefts.contains(id) && !rights.contains(id);
    for o in lefts.iter().filter_map(|id| comp.layer(*id)) {
        // Keeps a frame, stops at its source's end and at the next clip on its other tracks.
        // The source's ends on the frame grid.
        let (_, hi) = frame_span(comp.frame_rate, &s.project, o);
        to(&mut d, &|d: Tick| d.max((o.in_point + frame - o.out_point).min(Tick::ZERO)), &|| format!("“{}” before it would be shorter than a frame", o.name));
        to(&mut d, &|d: Tick| d.min((hi.max(o.out_point) - o.out_point).max(Tick::ZERO)), &|| {
            format!("“{}” before it has no more footage after its end", o.name)
        });
        let ln = lanes(o);
        for x in comp.layers.iter().filter(|x| fixed(&x.id) && x.in_point >= o.out_point && lanes(x).iter().any(|k| ln.contains(k))) {
            to(&mut d, &|d: Tick| d.min((x.in_point - o.out_point).max(Tick::ZERO)), &|| format!("“{}” is in the way", x.name));
        }
    }
    for o in rights.iter().filter_map(|id| comp.layer(*id)) {
        let (lo, _) = frame_span(comp.frame_rate, &s.project, o);
        to(&mut d, &|d: Tick| d.max((lo.min(o.in_point) - o.in_point).min(Tick::ZERO)), &|| {
            format!("“{}” after it has no more footage before its start", o.name)
        });
        to(&mut d, &|d: Tick| d.min((o.out_point - frame - o.in_point).max(Tick::ZERO)), &|| format!("“{}” after it would be shorter than a frame", o.name));
        let ln = lanes(o);
        for x in comp.layers.iter().filter(|x| fixed(&x.id) && x.out_point <= o.in_point && lanes(x).iter().any(|k| ln.contains(k))) {
            to(&mut d, &|d: Tick| d.max((x.out_point - o.in_point).min(Tick::ZERO)), &|| format!("“{}” is in the way", x.name));
        }
    }
    if d == Tick::ZERO && asked != Tick::ZERO && !drag_step(p) {
        let dir = if asked > Tick::ZERO { "later" } else { "earlier" };
        return Err(bad(CMD, format!("the clip can't slide {dir}: {why}")));
    }
    s.edit("Slide Edit", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            for l in c.layers.iter_mut() {
                if set.contains(&l.id) {
                    l.start_time += d;
                    l.in_point += d;
                    l.out_point += d;
                } else if lefts.contains(&l.id) {
                    l.out_point += d;
                } else if rights.contains(&l.id) {
                    l.in_point += d;
                }
            }
            Ok(())
        })
    })?;
    Ok(json!({"delta": secs(d), "trimmed": lefts.len() + rights.len()}))
}

/// Replace Clip (Alt-drop a Project item on a clip, or the clip menu's Replace with
/// Selected Project Item): the clips (`layers`, default the selected ones) show `item` (default
/// the Project panel's selection) instead of their source. They keep their place, tracks, fades,
/// transitions, effects and transform; the source sits under them where the old one did, moved
/// (then cut short) to fit when the new one is shorter. A linked part showing the same source
/// (detached sound) follows when the new item has what it plays; a joined clip whose new item has
/// no sound keeps only its picture, and one with no picture only its sound (an item with neither
/// what the clip shows is refused). Anchor points at the old source's centre move to the new one's.
fn replace(s: &mut Session, p: &Value) -> Result<Value> {
    use effectcraft_project::{FootageKind, ItemKind, LayerSource};
    const CMD: &str = "clip.replace";
    let cid = seq_id(s, p, CMD)?;
    let item = match p.get("item") {
        Some(Value::Number(n)) => n.as_u64().map(ItemId).ok_or_else(|| bad(CMD, "item: an item id"))?,
        Some(Value::String(name)) => s.project.find_by_name(name).map(|i| i.id).ok_or_else(|| bad(CMD, format!("no item `{name}`")))?,
        _ => *s.state.project_selection.first().ok_or_else(|| bad(CMD, "select an item in the Project panel"))?,
    };
    if s.project.comp_contains(item, cid) {
        return Err(bad(CMD, "a sequence can't contain itself"));
    }
    let it = s.project.item(item).ok_or_else(|| bad(CMD, "no such item"))?.clone();
    // (source, size, duration (None: no end), pictures, sound)
    let (src, size, dur, has_v, has_a) = match &it.kind {
        ItemKind::Comp(c) => (LayerSource::Comp { item }, (c.width, c.height), Some(c.duration), true, true),
        ItemKind::Footage(f) if matches!(f.kind, FootageKind::Data | FootageKind::Model) => return Err(bad(CMD, "data files and 3D models can't be clips")),
        ItemKind::Footage(f) if f.kind == FootageKind::Still => (LayerSource::Footage { item }, (f.width, f.height), None, true, false),
        ItemKind::Footage(f) => {
            let d = Tick(f.play_duration().0.saturating_mul(f.loop_count.max(1) as i64));
            (LayerSource::Footage { item }, (f.width, f.height), Some(d), f.has_video, f.has_audio)
        }
        ItemKind::Solid(so) => (LayerSource::Solid { item }, (so.width, so.height), None, true, false),
        ItemKind::Folder => return Err(bad(CMD, "folders can't be clips")),
    };
    let (_, sel) = layers_p(s, p)?;
    if sel.is_empty() {
        return Err(bad(CMD, "select a clip first"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    let replaceable = |l: &Layer| l.clip.is_some() && matches!(l.source, LayerSource::Footage { .. } | LayerSource::Comp { .. } | LayerSource::Solid { .. });
    let shows = |l: &Layer| l.clip.as_ref().is_some_and(|m| (m.video.is_some() && has_v) || (m.audio.is_some() && has_a));
    // Each picked clip with its linked parts of the same source, and the start time change the
    // picked clip needs (the group shares it, so picture and sound stay in sync).
    let mut groups: Vec<(Vec<LayerId>, Tick)> = vec![];
    let mut seen: HashSet<LayerId> = HashSet::new();
    let unlinked = b_p(p, "unlinked").unwrap_or(false);
    for id in &sel {
        let Some(l) = comp.layer(*id).filter(|l| replaceable(l)) else { continue };
        if seen.contains(id) {
            continue;
        }
        if !shows(l) {
            let video = l.clip.as_ref().is_some_and(|m| m.video.is_some());
            return Err(bad(CMD, if video { "the item has no pictures" } else { "the item has no sound" }));
        }
        let mut members = vec![*id];
        if !unlinked {
            for x in expand_links(&comp, &[*id]).into_iter().filter(|x| x != id).filter_map(|x| comp.layer(x)) {
                if replaceable(x) && x.source.item() == l.source.item() && shows(x) {
                    members.push(x.id);
                }
            }
        }
        if members.iter().any(|x| comp.layer(*x).is_some_and(|x| x.switches.locked)) {
            return Err(bad(CMD, "the clip (or a linked part) is locked"));
        }
        // The new source keeps covering the clip where it can: moved under it, else from its start.
        let shift = match dur {
            Some(dur) if l.props.get("timeRemap").is_none() && l.stretch > 0.0 => {
                let (lo, hi) = (l.comp_time(Tick::ZERO), l.comp_time(dur));
                if hi - lo < l.out_point - l.in_point || l.in_point < lo {
                    l.in_point - lo
                } else if l.out_point > hi {
                    l.out_point - hi
                } else {
                    Tick::ZERO
                }
            }
            _ => Tick::ZERO,
        };
        seen.extend(members.iter().copied());
        groups.push((members, shift));
    }
    if groups.is_empty() {
        return Err(bad(CMD, "select a footage, precomp or solid clip"));
    }
    let n: usize = groups.iter().map(|g| g.0.len()).sum();
    let old_sizes: HashMap<LayerId, (u32, u32)> = groups
        .iter()
        .flat_map(|g| g.0.iter())
        .filter_map(|id| comp.layer(*id))
        .filter_map(|l| Some((l.id, s.project.item(l.source.item()?)?.dimensions()?)))
        .collect();
    let frame = comp.frame_rate.frame_duration();
    let name = it.name.clone();
    s.edit("Replace Clip", None, |proj, _| {
        // The property groups a layer of the new source has (its sound's Audio Levels).
        let fresh = effectcraft_project::build::layer(proj, &comp, &name, src.clone(), size, dur);
        with_seq(proj, cid, true, |_, c, _| {
            for (members, shift) in &groups {
                for id in members {
                    let Some(l) = c.layer_mut(*id) else { continue };
                    l.source = src.clone();
                    l.name = name.clone();
                    l.start_time += *shift;
                    if let Some(dur) = dur.filter(|_| l.props.get("timeRemap").is_none() && l.stretch > 0.0) {
                        let (lo, hi) = (l.comp_time(Tick::ZERO), l.comp_time(dur));
                        l.in_point = l.in_point.max(lo);
                        l.out_point = l.out_point.min(hi).max(l.in_point + frame);
                    }
                    if let Some((ow, oh)) = old_sizes.get(id)
                        && let Some(a) = l.props.prop_mut("transform/anchor")
                        && a.keys.is_empty()
                        && let effectcraft_keyframe::Value::Vec3(v) = &mut a.value
                        && (v[0] - f64::from(*ow) / 2.0).abs() < 1e-6
                        && (v[1] - f64::from(*oh) / 2.0).abs() < 1e-6
                    {
                        v[0] = f64::from(size.0) / 2.0;
                        v[1] = f64::from(size.1) / 2.0;
                    }
                    if has_a
                        && l.props.sub("audio").is_none()
                        && let Some(g) = fresh.props.sub("audio")
                    {
                        l.props.children.push(g.clone().into());
                    }
                    let Some(m) = l.clip.as_mut() else { continue };
                    if !has_a && m.audio.is_some() {
                        m.audio = None;
                        m.own_audio = None;
                        l.switches.audio = false;
                        for f in [&mut m.fade_in, &mut m.fade_out].into_iter().flatten() {
                            f.audio = false;
                        }
                    }
                    if !has_v && m.video.is_some() {
                        m.video = None;
                        m.own_video = None;
                        l.switches.video = false;
                        for f in [&mut m.fade_in, &mut m.fade_out].into_iter().flatten() {
                            f.video = false;
                        }
                    }
                }
            }
            Ok(())
        })
    })?;
    Ok(json!({"replaced": n, "item": item.0}))
}

/// J / K / L in Edit view: `direction` forward (L: 1×, pressed again 2×, then 4×),
/// reverse (J: the same backwards) or stop (K); `rate` (−4 to 4) sets it directly. The app plays
/// it (with sound at 1× forward only); headless sessions accept and ignore it.
fn shuttle(s: &mut Session, p: &Value) -> Result<Value> {
    match str_p(p, "direction") {
        None | Some("forward" | "reverse" | "stop") => {}
        Some(_) => return Err(bad("playback.shuttle", "direction: forward | reverse | stop")),
    }
    if let Some(r) = p.get("rate").and_then(Value::as_i64)
        && !matches!(r, -4 | -2 | -1 | 0 | 1 | 2 | 4)
    {
        return Err(bad("playback.shuttle", "rate: -4, -2, -1, 0, 1, 2 or 4"));
    }
    super::frontend(s, "playback.shuttle", p)
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "clip.trimToTime",
            "Trim to Playhead",
            [],
            None,
            "{comp?, layers? (default the selected clips, else every clip under the playhead), edge: in|out, time? (s, default the playhead), ripple?, unlinked?} ([ / ] in Edit view)",
            in_edit_view,
            trim_to_time
        ),
        cmd!("clip.rippleTrimIn", "Ripple Trim In to Playhead", [], Some("Shift+["), "{comp?, layers?, time? (s)}", in_edit_view, |s, p| ripple_trim(
            s, p, "in"
        )),
        cmd!("clip.rippleTrimOut", "Ripple Trim Out to Playhead", [], Some("Shift+]"), "{comp?, layers?, time? (s)}", in_edit_view, |s, p| ripple_trim(
            s, p, "out"
        )),
        cmd!(
            "clip.nudge",
            "Nudge Clip",
            [],
            None,
            "{comp?, layers?, frames (negative = earlier), unlinked?} (Alt+Left / Right in Edit view; Shift: 10 frames)",
            has_clips,
            nudge
        ),
        cmd!("clip.copy", "Copy Clips", [], None, "{comp?, layers?, unlinked?} (with their linked parts)", has_clips, copy),
        cmd!("clip.cut", "Cut Clips", [], None, "{comp?, layers?, unlinked?}", has_clips, cut),
        cmd!(
            "clip.paste",
            "Paste Clips",
            [],
            None,
            "{comp?, time? (s, default the playhead), lane? (the copies' lowest track of that kind goes there), audio?, mode?: overwrite|insert}",
            in_edit_view,
            paste
        ),
        // No default key of its own since v0.10.0: Cmd+Shift+V is upstream's
        // `edit.pasteReversedKeyframes`, which the Edit view reroutes here for clips.
        cmd!("clip.pasteInsert", "Paste Insert", [], None, "{comp?, time? (s), lane?, audio?}", in_edit_view, paste_insert),
        cmd!(
            "clip.duplicate",
            "Duplicate Clips",
            [],
            None,
            "{comp?, layers?, time? (s; default the playhead, or after the clips when it is over them), mode?}",
            has_clips,
            duplicate
        ),
        cmd!("clip.closeGaps", "Close All Gaps", [], None, "{comp?, lane? (only this track), audio?}", super::edit_tracks::in_edit_view, close_gaps),
        cmd!("clip.markClip", "Mark Clip", [], None, "{comp?, layers?} (the work area spans the selected clips)", has_clips, mark_clip),
        // A3.
        cmd!("clip.slide", "Slide Clip", [], None, "{comp?, layers?, delta (s), unlinked?, resolve?, merge?} (Ctrl+Alt-drag a clip)", has_clips, slide),
        cmd!(
            "clip.replace",
            "Replace Clip",
            [],
            None,
            "{comp?, layers?, item? (default the Project selection), unlinked?} (Alt-drop a Project item on a clip)",
            has_clips,
            replace
        ),
        cmd!(
            "playback.shuttle",
            "Shuttle (J / K / L)",
            [],
            None,
            "{direction?: forward|reverse|stop, rate?: -4|-2|-1|0|1|2|4} (J / K / L in Edit view)",
            super::has_comp,
            shuttle
        ),
    ]
}

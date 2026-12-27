//! The clip commands: add, move, trim, split, delete, gap, fade, transition (split out of `commands/edit_tracks.rs`; a pure move).

use super::*;

pub use effectcraft_sequence_edit::next_on_track;
use effectcraft_sequence_edit::set_mate_transitions;
pub(in crate::cmd) use effectcraft_sequence_edit::subtract;
use effectcraft_sequence_edit::{Align, apply_handle_overlap, fit_overlap, handle_overlap, hold_overlap, restore_cut};

// ---------------------------------------------------------------- clips

/// Add `item` as a clip on video lane `lane` (audio on the audio lane of the same index; audio-only
/// sources on audio lane `lane`, or `audioLane`; an overwrite puts the sound on the next free lane
/// when another clip's sound is there, unless `replaceSound`) at `time`. `mode`: `insert` (clips crossing
/// `time` split, later clips pushed) or `overwrite`; default insert when ripple is on, else
/// overwrite. `in` / `out` (source seconds) pick the source range, by default the
/// footage's saved In / Out marks; the clip keeps the whole source.
pub(super) fn clip_add(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.add")?;
    let item = match p.get("item") {
        Some(Value::Number(n)) => n.as_u64().map(ItemId).ok_or_else(|| bad("clip.add", "item: an item id"))?,
        Some(Value::String(name)) => s.project.find_by_name(name).map(|i| i.id).ok_or_else(|| bad("clip.add", format!("no item `{name}`")))?,
        // Hollistic: only a missing `item` means the Project panel's selection (`null` used it too).
        Some(other) => return Err(bad("clip.add", format!("item must be a Project item's id or name, not {other}"))),
        None => *s.state.project_selection.first().ok_or_else(|| bad("clip.add", "missing `item`"))?,
    };
    if s.project.comp_contains(item, cid) {
        return Err(bad("clip.add", "a sequence can't contain itself"));
    }
    let mut comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    let it = s.project.item(item).ok_or_else(|| bad("clip.add", "no such item"))?.clone();
    // A sequence made to match its first clip takes this clip's format.
    let first = effectcraft_sequence_edit::first_clip_format(&comp, &it);
    if let Some(f) = first {
        effectcraft_sequence_edit::take_format(&mut comp, f);
    }
    let still = s.prefs.editing.still_seconds(s.prefs.import.still_seconds);
    // Hollistic: a still or solid has no source length, so `out` past the still duration makes the
    // clip that long (it was clamped to the still duration: an agent couldn't place a 14 s photo).
    let still = tick_p(p, "out").map_or(still, |o| o.seconds().max(still));
    let (src, size, dur) = match &it.kind {
        ItemKind::Comp(c) => (LayerSource::Comp { item }, (c.width, c.height), c.duration),
        ItemKind::Footage(f) if f.kind == FootageKind::Still => (LayerSource::Footage { item }, (f.width, f.height), Tick::from_seconds_f64(still)),
        ItemKind::Footage(f) if matches!(f.kind, FootageKind::Data | FootageKind::Model) => {
            return Err(bad("clip.add", "data files and 3D models can't be clips"));
        }
        ItemKind::Footage(f) => (LayerSource::Footage { item }, (f.width, f.height), Tick(f.play_duration().0.saturating_mul(f.loop_count.max(1) as i64))),
        ItemKind::Solid(so) => (LayerSource::Solid { item }, (so.width, so.height), Tick::from_seconds_f64(still)),
        ItemKind::Folder => return Err(bad("clip.add", "folders can't be clips")),
    };
    let fr = comp.frame_rate;
    // The source range: `in` / `out` (source s), else the footage's saved marks.
    let (src_in, src_out) = super::footage_marks::clip_range(&s.project, item, tick_p(p, "in"), tick_p(p, "out"), dur).map_err(|e| bad("clip.add", e))?;
    let at = tick_p(p, "time").unwrap_or_else(|| s.time_of(cid)).max(Tick::ZERO);
    let start = fr.snap_nearest(at);
    let dur = clip_length(fr, at, src_in, src_out, tick_p(p, "in"), tick_p(p, "out"), dur);
    let lane = p.get("lane").and_then(Value::as_u64).unwrap_or(0).min(64) as u16;
    let a_lane = p.get("audioLane").and_then(Value::as_u64).map(|v| v.min(64) as u16);
    let replace_sound = b_p(p, "replaceSound").unwrap_or(false);
    let ripple = comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
    // Settings ▸ Editing ▸ Frame Blending for Mismatched Clips: a clip whose frame
    // rate differs from the sequence's gets Frame Mix on its layer (and the sequence's switch on).
    let blend = s.prefs.editing.blend_mismatched && it.frame_rate().is_some_and(|r| (r.as_f64() - fr.as_f64()).abs() > 0.01);
    let insert = match str_p(p, "mode") {
        Some("insert") => true,
        Some("overwrite") => false,
        Some(_) => return Err(bad("clip.add", "mode: insert | overwrite")),
        None => ripple != RippleMode::Off,
    };
    // Settings ▸ Editing ▸ Scale Clips to Sequence: footage or a precomp of another
    // size than the sequence's fits (or fills) it (16:9 footage on a 9:16 sequence stayed at 100 %).
    let fit = match src {
        LayerSource::Footage { .. } | LayerSource::Comp { .. } => {
            // A sequence set to fill (a vertical version) fills whatever the setting says.
            let fit = if comp.edit.as_ref().is_some_and(|e| e.fill_clips) { effectcraft_sequence_edit::ClipFit::Fill } else { s.prefs.editing.clip_fit() };
            effectcraft_sequence_edit::clip_scale(fit, size, (comp.width, comp.height))
        }
        _ => 100.0,
    };
    let (snap, history) = (s.project.clone(), s.history.clone());
    let mut under = vec![];
    let id = s.edit("Add Clip", None, |proj, st| {
        let mut l = build::layer(proj, &comp, &it.name, src, size, Some(dur));
        if fit != 100.0
            && let Some(pr) = l.props.prop_mut("transform/scale")
        {
            pr.value = effectcraft_keyframe::Value::Vec3([fit, fit, 100.0]);
        }
        l.start_time = start - src_in;
        l.in_point = start;
        l.out_point = start + dur;
        with_seq(proj, cid, true, |snap, c, next| {
            if let Some(f) = first {
                effectcraft_sequence_edit::take_format(c, f);
            }
            // Clips keep their footage's name (several clips of one file are normal in an edit).
            l.name = it.name.clone();
            let (v, a) = edit_sequence::lanes_for(snap, &l, lane);
            // review: footage with pictures only; a sound-only item keeps its track
            // Hollistic: an overwrite never takes another clip's sound away, a named `audioLane`
            // included (it cut the music, or removed a clip on another picture track whole);
            // `replaceSound: true` does.
            let a = a.map(|x| match a_lane {
                Some(l) if insert || replace_sound => l,
                None if v.is_none() && insert => x,
                _ => free_sound_lane(c, a_lane.unwrap_or(x), v, start, start + dur),
            });
            if v.is_none() && a.is_none() {
                return Err(bad("clip.add", "the item has neither pictures nor sound"));
            }
            // Not onto a locked track (the clip landed on its locked clips and locked).
            let edit = c.edit.clone().unwrap_or_default();
            if let Some(t) = locked_track(&edit, false, v).or_else(|| locked_track(&edit, true, a)) {
                return Err(bad("clip.add", format!("the track {t} is locked")));
            }
            l.clip = Some(ClipMeta { video: v, audio: a, ..ClipMeta::default() });
            if blend {
                l.switches.frame_blend = effectcraft_project::FrameBlend::FrameMix;
                c.enable_frame_blending = true;
            }
            if c.duration < l.out_point {
                if c.work_area.1 >= c.duration {
                    c.work_area.1 = l.out_point;
                }
                c.duration = l.out_point;
            }
            let my_lanes = lanes(&l);
            if insert {
                // Split what crosses the insert point on the lanes involved, push the rest.
                // Linked parts crossing it too (`insert_crossing`).
                let (crossing, edge_lanes) = insert_crossing(c, ripple, &my_lanes, start);
                // Not inside a transition, like a split there.
                if inside_transition(c, &crossing, start) {
                    return Err(bad("clip.add", "the insert point is inside a transition: drop before or after it"));
                }
                let mode = if ripple == RippleMode::All { RippleMode::All } else { RippleMode::Track };
                // Nor onto a locked clip (it stays while the rest moves).
                if let Some(name) = insert_hits_locked(c, mode, &edge_lanes, start, dur) {
                    return Err(bad("clip.add", format!("the locked clip `{name}` is in the way: unlock it, or overwrite instead")));
                }
                // Nor run a pushed linked part onto one, or leave one of a group behind.
                if let Some(why) = insert_refusal(c, ripple, &my_lanes, start, dur, &HashSet::new(), *next) {
                    return Err(bad("clip.add", format!("{why}: unlock it, or overwrite instead")));
                }
                // And the linked parts after the insert point join the tails.
                insert_push(c, ripple, &my_lanes, start, dur, &HashSet::new(), next);
            } else if let Some(name) = lands_on_locked(c, &[(my_lanes.clone(), start, start + dur)]) {
                // An overwrite neither (it stayed stacked on the locked clip).
                return Err(bad("clip.add", format!("the locked clip `{name}` is in the way: unlock it first")));
            }
            let id = l.id;
            c.layers.insert(0, l);
            if !insert {
                under = spans_of(c, id);
                resolve(c, &HashSet::from([id]), false, next);
            }
            st.selected_layers = vec![id];
            st.selected_props.clear();
            st.selected_keys.clear();
            Ok(id)
        })
    })?;
    // A clip added to a reframed version (Edit to Music, Add Items, a drop) gets
    // Auto Reframe like the version's own clips, in the same undo step.
    let reframed = crate::cmd::reframe::reframe_added(s, cid, id, b_p(p, "analyze").unwrap_or(true));
    if reframed.is_some() {
        s.fold_undo("Add Clip", &snap, history);
    }
    let mut out = json!({"layer": id.0});
    // The sound's track: not always the one asked for.
    if let Some(a) = s.project.comp(cid).and_then(|c| c.layer(id)).and_then(|l| l.clip.as_ref()).and_then(|m| m.audio) {
        out["audioLane"] = json!(a);
    }
    if let Some(r) = reframed {
        out["autoReframe"] = r;
    }
    if let Some(c) = s.project.comp(cid) {
        tell_overwritten(c, &under, &mut out);
    }
    Ok(out)
}

/// How long `clip.add`'s clip is: from where it starts to where `in`..`out` ends, on the
/// sequence's frames. The range itself (`src_in`..`src_out`) is on the footage's frames, and a clip
/// of footage with another frame rate came out a frame short of the time asked for, so the next
/// clip left a black frame before it. Never more frames than the footage (`full` long) has.
fn clip_length(fr: effectcraft_time::FrameRate, at: Tick, src_in: Tick, src_out: Tick, asked_in: Option<Tick>, asked_out: Option<Tick>, full: Tick) -> Tick {
    let fd = fr.frame_duration();
    let on_source = fr.snap_nearest(src_out - src_in).max(fd);
    let Some(out) = asked_out.filter(|o| *o <= full) else { return on_source };
    let len = out - asked_in.map_or(src_in, |i| i.max(Tick::ZERO));
    if len <= Tick::ZERO {
        return on_source;
    }
    let mut dur = (fr.snap_nearest(at + len) - fr.snap_nearest(at)).max(fd);
    // The last frame still shows a picture of the footage.
    while dur > on_source && src_in + dur - fd >= full {
        dur -= fd;
    }
    dur
}

/// A clip before an overwrite: its id, name and span.
type Span = (LayerId, String, Tick, Tick);

/// Every clip but `but`, before `resolve`.
fn spans_of(c: &Comp, but: LayerId) -> Vec<Span> {
    c.layers.iter().filter(|l| l.id != but && l.clip.is_some()).map(|l| (l.id, l.name.clone(), l.in_point, l.out_point)).collect()
}

/// What an overwrite took from the clips in its way, into the reply: `removed` (gone whole) and
/// `trimmed` (cut shorter, or split round the new clip). Titles and drawings on the same track
/// went without a word.
fn tell_overwritten(c: &Comp, before: &[Span], out: &mut Value) {
    let (mut removed, mut trimmed) = (vec![], vec![]);
    for (id, name, a, b) in before {
        match c.layer(*id) {
            None => removed.push(json!({"layer": id.0, "name": name, "in": a.seconds(), "out": b.seconds()})),
            Some(l) if (l.in_point, l.out_point) != (*a, *b) => {
                trimmed.push(json!({"layer": id.0, "name": name, "in": l.in_point.seconds(), "out": l.out_point.seconds()}));
            }
            Some(_) => {}
        }
    }
    if !removed.is_empty() {
        out["removed"] = json!(removed);
    }
    if !trimmed.is_empty() {
        out["trimmed"] = json!(trimmed);
    }
}

/// The sound track for a clip added over `from..to` whose sound would land on `want`: when another
/// clip's sound is there that the new clip doesn't replace (`video`: its picture track, `None` for a
/// sound-only clip), the first track after it that is free, unlocked and not muted there, else
/// `want`. A clip with pictures replaces the clips on its own picture track only; a sound-only clip
/// replaces sound-only clips, never the sound of a clip with pictures (which went whole).
fn free_sound_lane(c: &Comp, want: u16, video: Option<u16>, from: Tick, to: Tick) -> u16 {
    let over = |lane: u16| {
        c.layers.iter().filter(move |o| o.in_point < to && from < o.out_point).filter_map(|o| o.clip.as_ref()).filter(move |m| m.audio == Some(lane))
    };
    let kept = |m: &ClipMeta| match video {
        Some(_) => m.video != video,
        None => m.video.is_some(),
    };
    if !over(want).any(kept) {
        return want;
    }
    let closed = |lane: u16| c.edit.as_ref().and_then(|e| e.audio_tracks.get(lane as usize)).is_some_and(|t| t.locked || t.off);
    (want + 1..=64).find(|&lane| over(lane).next().is_none() && !closed(lane)).unwrap_or(want)
}

/// Move clips by `delta` seconds (whole frames) and/or `lanes` video tracks (`audioLanes` audio
/// tracks; a clip's audio follows its video unless `audioLanes` is given). `resolve: true` (the
/// drop at the end of a drag) makes room: crossfades at short edge overlaps, overwrite
/// otherwise.
pub(super) fn clip_move(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.move")?;
    let ids = targets(s, p, cid, "clip.move")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    // Not without a locked linked part (the picture moved, its locked sound stayed).
    if !b_p(p, "unlinked").unwrap_or(false) {
        refuse_locked_links(comp, &ids, "clip.move")?;
    }
    let fr = comp.frame_rate;
    let mut d = fr.snap_nearest(tick_p(p, "delta").unwrap_or(Tick::ZERO));
    // Nothing moves before 0.
    let earliest = ids.iter().filter_map(|id| comp.layer(*id)).map(|l| l.in_point).min().unwrap_or(Tick::ZERO);
    d = d.max(Tick::ZERO - earliest);
    let dv = p.get("lanes").and_then(Value::as_i64).unwrap_or(0);
    // Told when a caption kept the selection on its lanes.
    let stayed = dv != 0 && has_caption(comp, &ids);
    let da_given = p.get("audioLanes").and_then(Value::as_i64);
    // One lane change for the whole selection (clamped clip by clip, a clip at the
    // first or last track stayed while the others moved, squeezing the arrangement); sound
    // following its picture changes tracks by the same amount.
    let ((vlo, vhi), (alo, ahi)) = (lane_room(comp, &ids, false), lane_room(comp, &ids, true));
    let (dv, da) = match da_given {
        Some(da) if da != dv => (dv.max(vlo).min(vhi), da.max(alo).min(ahi)),
        _ => {
            let d = dv.max(vlo.max(alo)).min(vhi.min(ahi));
            (d, d)
        }
    };
    // Nothing moves onto a locked track (it landed on the locked clips and locked).
    let edit = comp.edit.clone().unwrap_or_default();
    // Hollistic: a move makes at most as many new tracks as the selection spans, one for one clip
    // (`lanes: 100000` made 63 empty tracks). A drag stops there; a one-shot move asking for more
    // is refused.
    let clamp_new = |audio: bool, d: i64| -> Result<i64> {
        let lanes: Vec<i64> = ids.iter().filter_map(|id| comp.layer(*id)).filter_map(|l| l.clip.as_ref()?.lane(audio)).map(i64::from).collect();
        let (Some(top), Some(bottom)) = (lanes.iter().max().copied(), lanes.iter().min().copied()) else { return Ok(d) };
        // As many new tracks as the selection spans (one for a single clip).
        let room = (edit.tracks(audio).len() as i64).max(top + 1) - top + (top - bottom);
        if d <= room {
            return Ok(d);
        }
        if drag_step(p) {
            return Ok(room);
        }
        let kind = if audio { "audio" } else { "video" };
        Err(bad(
            "clip.move",
            format!("there are {} {kind} tracks: these clips can move up to {room} tracks up (one new track per track they span)", edit.tracks(audio).len()),
        ))
    };
    let together = dv == da;
    let (dv, da) = (clamp_new(false, dv)?, clamp_new(true, da)?);
    // Sound following its picture stays the same number of tracks away.
    let (dv, da) = if together { (dv.min(da), dv.min(da)) } else { (dv, da) };
    for m in ids.iter().filter_map(|id| comp.layer(*id)).filter_map(|l| l.clip.as_ref()) {
        for (audio, d) in [(false, dv), (true, da)] {
            if let Some(t) = locked_track(&edit, audio, m.lane(audio).map(|v| (i64::from(v) + d).clamp(0, 64) as u16)) {
                return Err(bad("clip.move", format!("the track {t} is locked")));
            }
        }
    }
    let fix = b_p(p, "resolve").unwrap_or(false);
    let d = s.edit("Move Clip", super::merge_p(p), |proj, st| {
        with_seq(proj, cid, !drag_step(p), |_, c, next| {
            let apply = |c: &mut Comp, d: Tick| {
                for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                    shift_layer(l, d);
                    if let Some(m) = l.clip.as_mut() {
                        m.video = m.video.map(|v| (v as i64).saturating_add(dv).clamp(0, 64) as u16);
                        m.audio = m.audio.map(|v| (v as i64).saturating_add(da).clamp(0, 64) as u16);
                    }
                }
            };
            // Not onto a locked clip (the drop's overwrite leaves it, so they stayed
            // stacked): a drag stops at its edge, a nudge or a one-shot move is refused.
            let d = clear_of_locked(c, d, drag_step(p), "clip.move", apply)?;
            apply(c, d);
            if fix {
                let set: HashSet<LayerId> = ids.iter().copied().collect();
                // A nudge (`clip.nudge`) overwrites: no new crossfade at a frame's
                // overlap (crossfades the clips already have are kept).
                let auto = c.edit.as_ref().map(|e| e.auto_crossfade);
                if b_p(p, "autoCrossfade") == Some(false)
                    && let Some(e) = c.edit.as_mut()
                {
                    e.auto_crossfade = false;
                }
                resolve(c, &set, true, next);
                if let (Some(a), Some(e)) = (auto, c.edit.as_mut()) {
                    e.auto_crossfade = a;
                }
                let alive: Vec<LayerId> = c.layers.iter().map(|l| l.id).collect();
                st.selected_layers.retain(|l| alive.contains(l));
            }
            Ok(d)
        })
    })?;
    let mut out = json!({"delta": secs(d), "lanes": dv, "audioLanes": da});
    if stayed {
        out["note"] = json!("captions stay on their lane");
    }
    Ok(out)
}

/// Trim clips' `edge` (in | out) by `delta` seconds (positive = later). Ripple on: the clip's
/// start stays put on an in-edge trim and later clips follow the change.
pub(super) fn clip_trim(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.trim")?;
    let ids = targets(s, p, cid, "clip.trim")?;
    // As a slip: nothing trims while a linked part is locked (the others trimmed
    // without it, so picture and sound went out of sync).
    if !b_p(p, "unlinked").unwrap_or(false) {
        refuse_locked_links(s.project.comp(cid).ok_or(EngineError::NoComp)?, &ids, "clip.trim")?;
    }
    let out_edge = match str_p(p, "edge") {
        Some("in") => false,
        Some("out") => true,
        _ => return Err(bad("clip.trim", "edge: in | out")),
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let frame = fr.frame_duration();
    let ripple = match b_p(p, "ripple") {
        Some(true) => comp.edit.as_ref().map(|e| if e.ripple == RippleMode::Off { RippleMode::Track } else { e.ripple }).unwrap_or(RippleMode::Track),
        Some(false) => RippleMode::Off,
        None => comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default(),
    };
    let mut d = fr.snap_nearest(tick_p(p, "delta").unwrap_or(Tick::ZERO));
    // One delta for every clip: the tightest limit wins.
    let set: HashSet<LayerId> = ids.iter().copied().collect();
    for l in ids.iter().filter_map(|id| comp.layer(*id)) {
        // The source's ends on the frame grid (an edge stopped between frames).
        let (lo, hi) = frame_span(fr, &s.project, l);
        // In edge: the source's head bounds it (rippled or not, the in point's source time
        // moves by d); out edge: the source's tail. A clip keeps at least a frame.
        let (mut dmin, mut dmax) = if out_edge {
            (l.in_point + frame - l.out_point, hi.max(l.out_point) - l.out_point)
        } else {
            (lo.min(l.in_point) - l.in_point, l.out_point - frame - l.in_point)
        };
        // Without ripple, an edge stops at the neighbour on its lanes.
        if ripple == RippleMode::Off {
            // Nor before the start (a still or a clip with source before it went there).
            if !out_edge {
                dmin = dmin.max(Tick::ZERO - l.in_point);
            }
            let ln = lanes(l);
            for o in comp.layers.iter().filter(|o| !set.contains(&o.id) && lanes(o).iter().any(|k| ln.contains(k))) {
                if out_edge && o.in_point >= l.out_point {
                    dmax = dmax.min(o.in_point - l.out_point);
                }
                // The clip crossfading with this one's tail: the tail stays inside it.
                if out_edge && o.in_point > l.in_point && o.in_point < l.out_point {
                    dmax = dmax.min((o.out_point - l.out_point).max(Tick::ZERO));
                }
                if !out_edge && o.out_point <= l.in_point {
                    dmin = dmin.max(o.out_point - l.in_point);
                }
                // The clip crossfading into this one's head: the head stays after its
                // start (it ran over the whole clip).
                if !out_edge && o.in_point < l.in_point && o.out_point > l.in_point {
                    dmin = dmin.max(o.in_point + frame - l.in_point);
                }
            }
        }
        d = d.clamp(dmin.min(Tick::ZERO), dmax.max(Tick::ZERO));
    }
    let d = s.edit("Trim Clip", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            let apply = |c: &mut Comp, d: Tick| {
                let edited: Vec<Layer> = c.layers.iter().filter(|l| set.contains(&l.id)).cloned().collect();
                for l in c.layers.iter_mut().filter(|l| set.contains(&l.id)) {
                    if out_edge {
                        l.out_point += d;
                    } else if ripple != RippleMode::Off {
                        // The source's in moves by d; the clip keeps its place and shortens at the end.
                        l.start_time -= d;
                        l.out_point -= d;
                    } else {
                        l.in_point += d;
                    }
                }
                if ripple != RippleMode::Off {
                    let change = if out_edge { d } else { Tick::ZERO - d };
                    let edges: Vec<Edge> = edited.iter().map(|e| Edge { lanes: lanes(e), t0: e.out_point, after_in: e.in_point }).collect();
                    ripple_shift(c, ripple, &edges, change, &set);
                }
            };
            // A rippled trim doesn't run the clip, or the clips it pushes, onto a
            // locked clip (it stays where a ripple leaves it): a drag stops there, a one-shot trim
            // is refused.
            let d = clear_of_locked(c, d, drag_step(p), "clip.trim", apply)?;
            apply(c, d);
            Ok(d)
        })
    })?;
    Ok(json!({"delta": secs(d)}))
}

/// Split the selected clips (link-expanded) at `time` (default the CTI), or every unlocked clip
/// under it when none is selected.
pub(super) fn clip_split(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.split")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let at_time = tick_p(p, "time").is_some(); // Hollistic: "at that time", not "the playhead"
    let t = comp.frame_rate.snap_nearest(tick_p(p, "time").unwrap_or_else(|| s.time_of(cid)));
    let (_, sel) = layers_p(s, p)?;
    // A selected bus (the FX button / mixer slot selects it) is no clip.
    let sel: Vec<LayerId> = sel.into_iter().filter(|id| comp.layer(*id).is_some_and(|l| !edit_sequence::is_bus(l))).collect();
    let ids: Vec<LayerId> =
        if sel.is_empty() { comp.layers.iter().filter(|l| l.in_point < t && l.out_point > t).map(|l| l.id).collect() } else { expand_links(comp, &sel) };
    // Never a bus (it spans the sequence; a split made an inert duplicate).
    let ids: Vec<LayerId> = ids
        .into_iter()
        .filter(|id| comp.layer(*id).is_some_and(|l| !l.switches.locked && !edit_sequence::is_bus(l) && l.in_point < t && l.out_point > t))
        .collect();
    // Not away from a locked linked part under the playhead (the picture was cut,
    // its locked sound wasn't): refused for a selection; with none, that clip is skipped.
    let held = |id: &LayerId| expand_links(comp, &[*id]).iter().filter_map(|x| comp.layer(*x)).any(|l| l.switches.locked && l.in_point < t && l.out_point > t);
    if !sel.is_empty() && ids.iter().any(held) {
        return Err(bad("clip.split", "a linked clip is locked"));
    }
    let ids: Vec<LayerId> = ids.iter().copied().filter(|id| !held(id)).collect();
    if ids.is_empty() {
        // Say when the playhead sits exactly on a clip's start or end (a cut is already there).
        let on_edge = if sel.is_empty() { comp.layers.iter().map(|l| l.id).collect() } else { expand_links(comp, &sel) };
        let edge = on_edge.iter().filter_map(|id| comp.layer(*id)).filter(|l| !l.switches.locked && !edit_sequence::is_bus(l)).find_map(|l| {
            if l.out_point == t {
                Some((l, "end"))
            } else if l.in_point == t {
                Some((l, "start"))
            } else {
                None
            }
        });
        if let Some((l, which)) = edge {
            let tc = effectcraft_time::format_timecode_ae(comp.frame_rate.frame_at(t + comp.display_start), comp.frame_rate, false);
            let what = if at_time { "That time" } else { "The playhead" };
            return Err(bad("clip.split", format!("{what} is at the {which} of {} ({tc}): nothing to split there", l.name)));
        }
        return Err(bad("clip.split", if at_time { "no unlocked clip at that time" } else { "no unlocked clip under the playhead" }));
    }
    // Not inside a transition (the tail lost it and the earlier clip's sound came
    // back at full volume under the later one).
    if inside_transition(comp, &ids, t) {
        return Err(bad("clip.split", "the playhead is inside a transition: split before or after it"));
    }
    let new = s.edit("Split Clip", None, |proj, st| {
        with_seq(proj, cid, true, |_, c, next| {
            let created = split_at(c, &ids, t, next);
            st.selected_layers = created.clone();
            Ok(created)
        })
    })?;
    Ok(json!(new.iter().map(|l| l.0).collect::<Vec<_>>()))
}

/// Delete clips (link-expanded). `ripple: true` closes the gap even with ripple off.
///
/// Hollistic (Detach Audio makes independent clips): the result lists every clip deleted
/// (`layers`) and the ones that went only because they are linked to (or grouped with) a clip
/// asked for (`linked`), so an agent sees when more went than it named:
/// `{deleted, layers: [ids], linked: [ids]}`.
pub(super) fn clip_delete(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.delete")?;
    let asked = layers_p(s, p)?.1;
    let ids = targets(s, p, cid, "clip.delete")?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    // Not without a locked linked part (it stayed behind on its own).
    if !b_p(p, "unlinked").unwrap_or(false) {
        refuse_locked_links(comp, &ids, "clip.delete")?;
    }
    let mode = comp.edit.as_ref().map(|e| e.ripple).unwrap_or_default();
    let mode = if b_p(p, "ripple").unwrap_or(false) && mode == RippleMode::Off { RippleMode::Track } else { mode };
    let label = if mode == RippleMode::Off { "Delete Clip" } else { "Ripple Delete" };
    s.edit(label, None, |proj, st| {
        with_seq(proj, cid, true, |_, c, _| {
            let mut cuts: HashMap<(bool, u16), Vec<(Tick, Tick)>> = HashMap::new();
            for l in c.layers.iter().filter(|l| ids.contains(&l.id)) {
                for k in lanes(l) {
                    cuts.entry(k).or_default().push((l.in_point, l.out_point));
                }
            }
            c.layers.retain(|l| !ids.contains(&l.id));
            // A gap still covered by another clip on the lane isn't a gap.
            for ((audio, lane), spans) in cuts.iter_mut() {
                let covered: Vec<(Tick, Tick)> =
                    merge(c.layers.iter().filter(|l| lanes(l).contains(&(*audio, *lane))).map(|l| (l.in_point, l.out_point)).collect());
                *spans = subtract(&merge(spans.clone()), &covered);
            }
            ripple_close(c, mode, &cuts, &HashSet::new());
            st.selected_layers.retain(|l| !ids.contains(l));
            Ok(())
        })
    })?;
    Ok(json!({
        "deleted": ids.len(),
        "layers": ids.iter().map(|l| l.0).collect::<Vec<_>>(),
        "linked": ids.iter().filter(|l| !asked.contains(l)).map(|l| l.0).collect::<Vec<_>>(),
    }))
}

/// Close the gap at `time` on a track (`lane`, `audio`): later clips on it (everything with
/// ripple All) move left to the end of the previous clip.
pub(super) fn close_gap(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.closeGap")?;
    let audio = audio_p(p);
    let lane = p.get("lane").and_then(Value::as_u64).unwrap_or(0) as u16;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let t = tick_p(p, "time").unwrap_or_else(|| s.time_of(cid));
    let lay = edit_sequence::layout(&s.project, comp);
    let kind = if audio { BarKind::Audio } else { BarKind::Video };
    let on: Vec<&Layer> = lay.bars.iter().filter(|b| b.kind == kind && b.lane == lane).filter_map(|b| comp.layer(b.layer)).collect();
    // A time inside a clip isn't a gap (the gaps around the clip closed over it).
    if on.iter().any(|l| l.in_point < t && l.out_point > t) {
        return Err(bad("clip.closeGap", "the time is inside a clip, not a gap"));
    }
    let prev = on.iter().map(|l| l.out_point).filter(|e| *e <= t).max().unwrap_or(Tick::ZERO);
    let next_in = on.iter().map(|l| l.in_point).filter(|i| *i >= t).min().ok_or_else(|| bad("clip.closeGap", "no clip after the gap"))?;
    if next_in <= prev {
        return Err(bad("clip.closeGap", "no gap there"));
    }
    let mode = match comp.edit.as_ref().map(|e| e.ripple) {
        Some(RippleMode::All) => RippleMode::All,
        _ => RippleMode::Track,
    };
    let closed = s.edit("Close Gap", None, |proj, _| {
        with_seq(proj, cid, true, |_, c, _| {
            let cuts = HashMap::from([((audio, lane), vec![(prev, next_in)])]);
            let ins: HashMap<LayerId, Tick> = c.layers.iter().map(|l| (l.id, l.in_point)).collect();
            ripple_close(c, mode, &cuts, &HashSet::new());
            // How far the clips came (a group with a locked part keeps the gap, a
            // clip held back by a linked part's track closes less): the reply said the whole gap
            // closed when nothing moved.
            // Measured on the gap's own track (with ripple All the other tracks
            // closed up while the held group kept the gap, and the reply said `closed`).
            let closed = c
                .layers
                .iter()
                .filter(|l| lanes(l).contains(&(audio, lane)))
                .filter_map(|l| ins.get(&l.id).filter(|i| **i >= next_in).map(|i| *i - l.in_point))
                .fold(Tick::ZERO, Tick::max);
            if closed <= Tick::ZERO {
                return Err(bad("clip.closeGap", "no gap can close (a linked clip is locked, or linked clips hold it)"));
            }
            Ok(closed)
        })
    })?;
    Ok(json!({"closed": secs(closed)}))
}

/// Set or remove a fade: `edge` in | out, `length` seconds (0 removes), `curve`, `video` /
/// `audio` (default both; a detached part fades only what it has).
pub(super) fn clip_fade(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.fade")?;
    let ids = targets(s, p, cid, "clip.fade")?;
    let out_edge = match str_p(p, "edge") {
        Some("in") => false,
        Some("out") => true,
        _ => return Err(bad("clip.fade", "edge: in | out")),
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fr = comp.frame_rate;
    let default_curve = comp.edit.as_ref().map(|e| e.default_fade_curve).unwrap_or_default();
    let len = tick_p(p, "length").map(|t| fr.snap_nearest(t).max(Tick::ZERO));
    let curve = match str_p(p, "curve") {
        None => None,
        Some(c) => Some(FadeCurve::from_id(c).ok_or_else(|| bad("clip.fade", "curve: linear | smooth | fast | slow | sharp"))?),
    };
    let (video, audio) = (b_p(p, "video"), b_p(p, "audio"));
    // A fade in on a clip with a transition is refused (it dropped the transition,
    // so the outgoing clip's sound and picture stayed at full under the overlap); removing a fade
    // there (length 0) is fine.
    if !out_edge {
        for l in ids.iter().filter_map(|id| comp.layer(*id)) {
            let Some(m) = l.clip.as_ref().filter(|m| m.transition_in.is_some()) else { continue };
            if len.unwrap_or(m.fade_in.map(|f| f.len).unwrap_or(Tick::ZERO)).min(l.out_point - l.in_point) > Tick::ZERO {
                return Err(bad("clip.fade", "the clip has a transition at its in point: remove the transition first"));
            }
        }
    }
    s.edit("Fade", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                let dur = l.out_point - l.in_point;
                let Some(m) = l.clip.as_mut() else { continue };
                let slot = if out_edge { &mut m.fade_out } else { &mut m.fade_in };
                let cur = *slot;
                let len = len.unwrap_or(cur.map(|f| f.len).unwrap_or(Tick::ZERO)).min(dur);
                if len <= Tick::ZERO {
                    *slot = None;
                    continue;
                }
                let base = cur.unwrap_or(Fade { len, curve: default_curve, video: true, audio: true });
                let f = Fade {
                    len,
                    curve: curve.unwrap_or(base.curve),
                    video: video.unwrap_or(base.video) && m.video.is_some(),
                    audio: audio.unwrap_or(base.audio) && m.audio.is_some(),
                };
                *slot = (f.video || f.audio).then_some(f);
            }
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

/// A transition on the in edge of `layer` (default the selected clip) with the previous clip on
/// its track: `kind` dissolve | dip, `curve`, `length` seconds (default the sequence's). Adjacent
/// clips are made to overlap by moving this clip and the later ones on its tracks left.
/// With Ripple off the overlap comes from the clips' handles instead and nothing
/// moves (`align` centre | start | end; by default centred on the cut, or as near it as the
/// handles allow); refused when the handles are too short. `ripple: true | false` overrides the
/// sequence's mode for this transition.
/// `remove: true` removes it (the earlier clip is cut at this clip's in point).
pub(super) fn clip_transition(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.transition")?;
    let (_, sel) = layers_p(s, p)?;
    if sel.is_empty() {
        return Err(bad("clip.transition", "select the clip after the cut"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    // `edge: out` (the clip menu's Transition at Out Point): the transition goes on the
    // in edge of the clip that follows this one on its tracks.
    // Every selected clip's cut (one undo step); a clip with none after it on its
    // track is left out of a many-cut call.
    let many = sel.len() > 1;
    let mut ids: Vec<LayerId> = vec![];
    for id in sel {
        match str_p(p, "edge") {
            Some("out") => match next_on_track(comp, id) {
                Some(n) => ids.push(n),
                None if many => {}
                None => return Err(bad("clip.transition", "no clip follows this one on its track")),
            },
            _ => ids.push(id),
        }
    }
    if ids.is_empty() {
        return Err(bad("clip.transition", "no clip follows the selected clips on their tracks"));
    }
    ids.sort_by_key(|i| comp.layer(*i).map_or(Tick::ZERO, |l| l.in_point));
    ids.dedup();
    let edit = comp.edit.clone().unwrap_or_default();
    let fr = comp.frame_rate;
    let kind = match str_p(p, "kind") {
        None => None,
        Some(k) => Some(TransitionKind::from_id(k).ok_or_else(|| {
            let ids: Vec<&str> = TransitionKind::ALL.iter().map(|k| k.id()).collect();
            bad("clip.transition", format!("kind: {}", ids.join(" | ")))
        })?),
    };
    // A Wipe's / Push's direction and a Dip's colour.
    let direction = match str_p(p, "direction") {
        None => None,
        Some(d) => Some(edit_sequence::Direction::from_id(d).ok_or_else(|| bad("clip.transition", "direction: left | right | up | down"))?),
    };
    let colour = transition_colour_p(p)?;
    let curve = match str_p(p, "curve") {
        None => None,
        Some(c) => Some(FadeCurve::from_id(c).ok_or_else(|| bad("clip.transition", "curve: linear | smooth | fast | slow | sharp"))?),
    };
    let remove = b_p(p, "remove").unwrap_or(false);
    let align = match str_p(p, "align") {
        None => None,
        Some(a) => Some(Align::from_id(a).ok_or_else(|| bad("clip.transition", "align: centre | start | end"))?),
    };
    // What to do when the handles are too short (Ripple off): `shorten` (the longest
    // transition they allow) or `hold` (hold the clips' first / last frame for the missing frames).
    let fit = match str_p(p, "fit") {
        None => None,
        Some(f @ ("shorten" | "hold")) => Some(f),
        Some(_) => return Err(bad("clip.transition", "fit: shorten | hold")),
    };
    // `ripple`: true moves the clips (as Ripple on), false uses the handles, by default the sequence's mode.
    let handles = b_p(p, "ripple").map_or(edit.ripple == RippleMode::Off, |r| !r);
    // `length: "2 beats"` = that many beats at the first cut, the spacing of the beat markers around it.
    let asked = match p.get("length").and_then(Value::as_str).and_then(effectcraft_sequence_edit::string_out::parse_beats) {
        Some(n) => {
            let cut = ids.first().and_then(|i| comp.layer(*i)).map_or(Tick::ZERO, |l| l.in_point);
            let beats = super::beat_marker_times(comp);
            let gap = effectcraft_sequence_edit::string_out::beat_spacing(&beats, cut)
                .ok_or_else(|| bad("clip.transition", "length in beats needs beat markers (Detect Beats on the music first)"))?;
            Some(Tick::from_seconds_f64(gap.seconds() * n))
        }
        None => tick_p(p, "length"),
    };
    let len = fr.snap_nearest(asked.unwrap_or(edit.default_transition)).max(fr.frame_duration());
    let r = s.edit(if remove { "Remove Transition" } else { "Transition" }, super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |snap, c, next| {
            // The transition on one cut (`id`: the clip after it).
            let one = |c: &mut Comp, next: &mut u64, id: LayerId| -> Result<()> {
                let bi = c.layers.iter().position(|l| l.id == id).ok_or_else(|| bad("clip.transition", "no such clip"))?;
                let b = c.layers[bi].clone();
                let blanes = lanes(&b);
                // The previous clip on one of its lanes: overlapping its in edge, else ending at it.
                let prev = c
                    .layers
                    .iter()
                    .enumerate()
                    .filter(|(i, o)| *i != bi && lanes(o).iter().any(|k| blanes.contains(k)) && o.in_point < b.in_point && o.out_point >= b.in_point)
                    .max_by_key(|(_, o)| (o.out_point, o.in_point))
                    .map(|(i, _)| i);
                // The outgoing clip and its parts that start before the cut stay
                // put (a group holding both clips moved as one), and the parts linked to this clip
                // (detached sound) take the transition too.
                let hold: HashSet<LayerId> = match prev {
                    Some(ai) => expand_links(c, &[c.layers[ai].id]).into_iter().filter(|x| c.layer(*x).is_some_and(|l| l.in_point < b.in_point)).collect(),
                    None => HashSet::new(),
                };
                let mates: Vec<LayerId> = expand_links(c, &[id]).into_iter().filter(|x| *x != id && !hold.contains(x)).collect();
                if remove {
                    // A handle transition goes back to the cut it stands on.
                    if let Some(ai) = prev
                        && !restore_cut(c, c.layers[ai].id, id, &hold, &mates)
                    {
                        let cut = b.in_point;
                        c.layers[ai].out_point = cut;
                    }
                    if let Some(m) = c.layers[bi].clip.as_mut() {
                        m.transition_in = None;
                    }
                    set_mate_transitions(c, &mates, &hold, None);
                    return Ok(());
                }
                let ai = prev.ok_or_else(|| bad("clip.transition", "no clip ends at this clip's start on its track"))?;
                let a = c.layers[ai].clone();
                let cur = a.out_point - b.in_point;
                // The overlap: at most half of either clip. a transition the clip has
                // keeps its overlap unless a `length` is given (changing its kind or curve reset it to
                // the default length and moved the clips after it).
                // Any `length` counts, `"2 beats"` too.
                let keep = asked.is_none() && cur > Tick::ZERO && b.clip.as_ref().is_some_and(|m| m.transition_in.is_some());
                // Whole frames: B's new in point is rounded up onto the grid (half of an
                // odd number of frames left it between frames).
                let want = if keep {
                    cur
                } else {
                    let raw = len.min(Tick((a.out_point - a.in_point).0 / 2)).min(Tick((b.out_point - b.in_point).0 / 2));
                    (a.out_point - ceil_frame(fr, a.out_point - raw)).max(a.out_point - fr.snap(a.out_point - fr.frame_duration()))
                };
                let shift = cur - want;
                // Ripple off: the overlap from the handles, nothing moves (B and every
                // later clip moved left: a cut-to-music edit lost its sync). An unchanged overlap
                // (a new kind or curve) stays as it is.
                // The cut the transition stands on (`None` inside: at B's in point).
                let mut new_cut = None;
                if handles && (shift != Tick::ZERO || align.is_some()) {
                    let plan = match fit {
                        Some("shorten") => fit_overlap(snap, c, &a, &b, &hold, &mates, want, align),
                        Some(_) => hold_overlap(snap, c, next, &a, &b, &hold, &mates, want, align),
                        None => handle_overlap(snap, c, &a, &b, &hold, &mates, want, align),
                    }
                    .map_err(|e| bad("clip.transition", e))?;
                    apply_handle_overlap(c, &plan);
                    new_cut = Some(Some(plan.cut - plan.b_in));
                } else if shift != Tick::ZERO {
                    new_cut = Some(None);
                    // B and everything after it on B's tracks move so the overlap is `want`.
                    let t0 = b.in_point;
                    let mut shifts: HashMap<LayerId, Tick> =
                        c.layers.iter().filter(|l| l.in_point >= t0 && lanes(l).iter().any(|k| blanes.contains(k))).map(|l| (l.id, shift)).collect();
                    let pass: HashSet<LayerId> = expand_links(c, &[a.id]).into_iter().collect();
                    // A later group that can't follow B by the full amount used to be
                    // held back alone: a gap. B moves only as far as every group can, or the
                    // transition is refused.
                    let shift = followable_shift(c, &shifts, shift, &hold, &pass, fr, t0);
                    if shift == Tick::ZERO {
                        // A locked clip that has to follow is named.
                        if let Some(name) = locked_follower(c, &shifts, &hold) {
                            return Err(bad("clip.transition", format!("the locked clip `{name}` is in the way: unlock it first")));
                        }
                        return Err(bad(
                            "clip.transition",
                            "a later clip can't move left with this one (an earlier clip is in the way on its track): no room for a transition here",
                        ));
                    }
                    shifts.values_mut().for_each(|d| *d = shift);
                    // With ripple All the clips on the other tracks follow
                    // too, each as far as the clip before it lets it (it doesn't hold B back), and the
                    // markers. Captions are placed from their words, a bus spans the sequence.
                    if edit.ripple == RippleMode::All {
                        for l in c.layers.iter().filter(|l| l.in_point >= t0 && !l.switches.locked && l.caption.is_none() && !edit_sequence::is_bus(l)) {
                            shifts.entry(l.id).or_insert(shift);
                        }
                        for m in c.markers.iter_mut().filter(|m| m.time >= t0) {
                            m.time += shift;
                        }
                    }
                    // A shorter transition pushes B and the clips after it right: not
                    // onto a locked clip (it stays put).
                    if shift > Tick::ZERO {
                        let mut t = c.clone();
                        apply_shifts_over(&mut t, &shifts, &hold, &pass);
                        if let Some((name, _)) = locked_hit(c, &t) {
                            return Err(bad("clip.transition", format!("the locked clip `{name}` is in the way: unlock it first")));
                        }
                        // Nor leave a locked part of a pushed clip's group behind.
                        if let Some(name) = left_behind_by(c, &t, |u| apply_shifts_over(u, &shifts, &hold, &pass)) {
                            return Err(left_behind_error("clip.transition", &name));
                        }
                    }
                    apply_shifts_over(c, &shifts, &hold, &pass);
                }
                let mut made = None;
                if let Some(m) = c.layers.iter_mut().find(|l| l.id == id).and_then(|l| l.clip.as_mut()) {
                    let base = m.transition_in.unwrap_or(Transition { kind: TransitionKind::Dissolve, curve: edit.default_fade_curve, ..Default::default() });
                    m.transition_in = Some(Transition {
                        kind: kind.unwrap_or(base.kind),
                        curve: curve.unwrap_or(base.curve),
                        direction: direction.unwrap_or(base.direction),
                        colour: colour.unwrap_or(base.colour),
                        cut: new_cut.unwrap_or(base.cut),
                    });
                    m.fade_in = None;
                    made = m.transition_in;
                }
                set_mate_transitions(c, &mates, &hold, made);
                Ok(())
            };
            // Each cut on a copy, kept when it worked; a cut that can't is skipped and
            // counted (a single cut keeps its own refusal).
            let (mut done, mut skipped, mut covered) = (0usize, vec![], HashSet::new());
            let mut first_err = None;
            // A refused cut's parts (counted once).
            let mut refused: HashSet<LayerId> = HashSet::new();
            for &id in &ids {
                if covered.contains(&id) {
                    continue;
                }
                if many && !remove && !has_prev(c, id) {
                    continue;
                }
                let (mut t, mut n) = (c.clone(), *next);
                match one(&mut t, &mut n, id) {
                    Ok(()) => {
                        // Only the parts this cut gave the transition to (a
                        // group's link id spans its other cuts too).
                        covered.extend(
                            cut_parts(c, id)
                                .into_iter()
                                .filter(|x| remove || t.layer(*x).and_then(|l| l.clip.as_ref()).is_some_and(|m| m.transition_in.is_some())),
                        );
                        *c = t;
                        *next = n;
                        done += 1;
                    }
                    Err(e) if many => {
                        if !refused.contains(&id) {
                            skipped.push(id.0);
                        }
                        refused.extend(cut_parts(c, id));
                        first_err.get_or_insert(e);
                    }
                    Err(e) => return Err(e),
                }
            }
            if done == 0
                && let Some(e) = first_err
            {
                return Err(e);
            }
            Ok((done, skipped))
        })
    });
    let (done, skipped) = r?;
    if !many {
        return Ok(Value::Null);
    }
    let n = done + skipped.len();
    let message = (!skipped.is_empty()).then(|| format!("{} of {n} cuts need longer handles", skipped.len()));
    Ok(json!({"applied": done, "cuts": n, "skipped": skipped, "message": message}))
}

/// `id` and its linked parts that start with it (the parts of its cut).
fn cut_parts(c: &Comp, id: LayerId) -> Vec<LayerId> {
    let t = c.layer(id).map(|l| l.in_point);
    expand_links(c, &[id]).into_iter().filter(|x| c.layer(*x).map(|l| l.in_point) == t).collect()
}

/// Whether a clip ends at or overlaps the in point of `id` on one of its tracks
/// (the cut `clip.transition` works on).
fn has_prev(c: &Comp, id: LayerId) -> bool {
    let Some(b) = c.layer(id) else { return false };
    let bl = lanes(b);
    c.layers.iter().any(|o| o.id != id && lanes(o).iter().any(|k| bl.contains(k)) && o.in_point < b.in_point && o.out_point >= b.in_point)
}

/// `colour` of `clip.transition`: absent → unchanged (`None`); `null` or
/// "background" → the comp background; "black", "white", "#rrggbb" or `[r, g, b]` (0-1).
fn transition_colour_p(p: &Value) -> Result<Option<Option<[f32; 3]>>> {
    let err = || bad("clip.transition", "colour: [r, g, b] (0-1) | \"#rrggbb\" | \"black\" | \"white\" | \"background\"");
    let Some(v) = p.get("colour") else { return Ok(None) };
    if v.is_null() {
        return Ok(Some(None));
    }
    if let Some(s) = v.as_str() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "background" | "none" => Ok(Some(None)),
            "black" => Ok(Some(Some([0.0; 3]))),
            "white" => Ok(Some(Some([1.0; 3]))),
            hex => {
                let h = hex.strip_prefix('#').filter(|h| h.len() == 6 && h.is_ascii()).ok_or_else(err)?;
                let ch = |i: usize| h.get(i..i + 2).and_then(|x| u8::from_str_radix(x, 16).ok()).map(|x| x as f32 / 255.0).ok_or_else(err);
                Ok(Some(Some([ch(0)?, ch(2)?, ch(4)?])))
            }
        };
    }
    let a = v.as_array().filter(|a| a.len() == 3).ok_or_else(err)?;
    let mut c = [0.0f32; 3];
    for (o, x) in c.iter_mut().zip(a) {
        *o = x.as_f64().ok_or_else(err)?.clamp(0.0, 1.0) as f32;
    }
    Ok(Some(Some(c)))
}

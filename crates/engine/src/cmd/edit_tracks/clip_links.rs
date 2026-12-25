//! The clip commands: link, group, gain, switch, select, info (split out of `commands/edit_tracks.rs`; a pure move).

use super::*;

pub(crate) use effectcraft_sequence_edit::{level_db, shift_levels};

/// Detach the audio of joined clips: the audio becomes its own layer (a copy with Video off)
/// on the same audio lane.
///
/// Hollistic (Detach Audio makes independent clips): a clip in no group gives two clips that move,
/// trim and delete on their own (CapCut's Extract Audio, Filmora's Detach Audio); a grouped clip's
/// parts stay in its group (A1). `keepLink: true` links the two parts instead (upstream's
/// behaviour), for the edits that detach a sound to keep it in sync with its picture (Hold Last
/// Frame, Cut to Active Speaker). The result names what it made:
/// `{video: [ids], audio: [ids], pairs: [{video, audio, link}]}` (`link` null = independent).
pub(super) fn detach_audio(s: &mut Session, p: &Value) -> Result<Value> {
    let keep = b_p(p, "keepLink").unwrap_or(false);
    detach(s, p, "clip.detachAudio", "Detach Audio", if keep { Detach::Linked } else { Detach::Free })
}

/// Hollistic (Detach Audio makes independent clips): what a detached clip's two parts keep.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Detach {
    /// `clip.detachAudio`: independent, unless the clip is in a group (its parts stay in it).
    Free,
    /// `clip.detachAudio {keepLink: true}`: linked to each other (or still in the clip's group).
    Linked,
    /// `clip.toggleLink`: independent, and a grouped clip leaves its group.
    Unlink,
}

/// [`detach_audio`]; with `Detach::Unlink` the picture and the sound of a clip that is in no
/// group also lose their link (and a grouped clip leaves its group), so they move independently (`clip.toggleLink`).
fn detach(s: &mut Session, p: &Value, cmd: &str, label: &str, mode: Detach) -> Result<Value> {
    let unlink = mode == Detach::Unlink;
    let cid = seq_id(s, p, cmd)?;
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lay = edit_sequence::layout(&s.project, comp);
    let joined: Vec<LayerId> = ids
        .iter()
        .copied()
        .filter(|id| lay.bar(*id, BarKind::Video).is_some() && lay.bar(*id, BarKind::Audio).is_some() && comp.layer(*id).is_some_and(|l| !l.switches.locked))
        .collect();
    if joined.is_empty() {
        return Err(bad(cmd, "select a clip with picture and sound"));
    }
    // A grouped clip's parts stay in its group (under a new id, see `regroup`).
    let groups: Vec<Option<u64>> = joined.iter().map(|id| comp.layer(*id).and_then(link_of)).collect();
    let made = s.edit(label, None, |proj, st| {
        let mut links: Vec<Option<u64>> = vec![];
        let mut renewed: HashMap<u64, u64> = HashMap::new();
        for g in &groups {
            links.push(match g {
                Some(_) if unlink => None, // U frees both parts from the group
                Some(k) => Some(*renewed.entry(*k).or_insert_with(|| proj.alloc())),
                None if mode == Detach::Linked => Some(proj.alloc()),
                None => None, // Hollistic: independent parts (deleting the sound deleted the picture)
            });
        }
        with_seq(proj, cid, true, |_, c, next| {
            for (from, to) in &renewed {
                regroup(c, *from, *to);
            }
            let mut made = vec![];
            for (id, link) in joined.iter().zip(links) {
                let Some(i) = c.layers.iter().position(|l| l.id == *id) else { continue };
                let mut a = c.layers[i].clone();
                super::edit::reid(&mut a, next);
                a.name = format!("{} (audio)", a.name);
                a.switches.video = false;
                if let Some(m) = a.clip.as_mut() {
                    m.video = None;
                    m.own_video = None;
                    m.link = link;
                    for f in [&mut m.fade_in, &mut m.fade_out].into_iter().flatten() {
                        f.video = false;
                    }
                }
                let v = &mut c.layers[i];
                v.switches.audio = false;
                if let Some(m) = v.clip.as_mut() {
                    m.audio = None;
                    m.own_audio = None;
                    m.link = link;
                    for f in [&mut m.fade_in, &mut m.fade_out].into_iter().flatten() {
                        f.audio = false;
                    }
                }
                made.push((*id, a.id, link));
                c.layers.insert(i + 1, a);
            }
            // A group left with one clip is no group.
            for k in groups.iter().flatten().filter(|_| unlink) {
                let rest: Vec<usize> = (0..c.layers.len()).filter(|i| link_of(&c.layers[*i]) == Some(*k)).collect();
                if let [only] = rest[..]
                    && let Some(m) = c.layers[only].clip.as_mut()
                {
                    m.link = None;
                }
            }
            st.selected_layers = joined.iter().copied().chain(made.iter().map(|m| m.1)).collect();
            Ok(made)
        })
    })?;
    // Hollistic: the picture ids too, and whether each pair is still linked (a grouped clip's
    // parts stay in its group, `keepLink` links them), so an agent knows what moves together.
    Ok(json!({
        "video": made.iter().map(|m| m.0.0).collect::<Vec<_>>(),
        "audio": made.iter().map(|m| m.1.0).collect::<Vec<_>>(),
        "pairs": made.iter().map(|m| json!({"video": m.0.0, "audio": m.1.0, "link": m.2})).collect::<Vec<_>>(),
    }))
}

/// Re-link: a picture-only clip and an audio-only clip of the same source and timing join back
/// into one layer; anything else is grouped (linked).
pub(super) fn relink(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.relink")?;
    let (_, ids) = layers_p(s, p)?;
    if ids.len() < 2 {
        return Err(bad("clip.relink", "select a picture clip and its audio"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let sel: Vec<&Layer> = ids.iter().filter_map(|id| comp.layer(*id)).collect();
    let pic = sel.iter().find(|l| l.clip.as_ref().is_some_and(|c| c.video.is_some() && c.audio.is_none()));
    let snd = sel.iter().find(|l| l.clip.as_ref().is_some_and(|c| c.video.is_none() && c.audio.is_some()));
    let pair = match (pic, snd) {
        (Some(v), Some(a))
            if sel.len() == 2
                && v.source == a.source
                && v.start_time == a.start_time
                && v.in_point == a.in_point
                && v.out_point == a.out_point
                && (v.stretch - a.stretch).abs() < 1e-9 =>
        {
            Some((v.id, a.id))
        }
        _ => None,
    };
    let Some((vid, aid)) = pair else { return group(s, p) };
    s.edit("Re-link Audio", None, |proj, st| {
        with_seq(proj, cid, true, |_, c, _| {
            join_pair(c, vid, aid)?;
            st.selected_layers = vec![vid];
            Ok(())
        })
    })?;
    Ok(json!({"layer": vid.0}))
}

/// The audio-only clip `aid` joins back into the picture-only clip `vid` (one layer).
fn join_pair(c: &mut Comp, vid: LayerId, aid: LayerId) -> Result<()> {
    let a = c.layer(aid).cloned().ok_or_else(|| bad("clip.relink", "no audio clip"))?;
    let am = a.clip.clone().unwrap_or_default();
    // A clip in a group (its link shared beyond this pair) stays in it; U twice
    // on a grouped clip took it out of its group.
    let group = c.layer(vid).and_then(link_of).filter(|k| c.layers.iter().any(|l| l.id != vid && l.id != aid && link_of(l) == Some(*k)));
    let v = c.layer_mut(vid).ok_or_else(|| bad("clip.relink", "no picture clip"))?;
    v.switches.audio = am.own_audio.unwrap_or(a.switches.audio);
    if let Some(levels) = a.props.prop(edit_sequence::LEVELS).cloned()
        && let Some(dst) = v.props.prop_mut(edit_sequence::LEVELS)
    {
        // The audio clip's levels and its baked keys (re-baked by the sync).
        dst.value = levels.value;
        dst.keys = levels.keys;
    }
    if let Some(m) = v.clip.as_mut() {
        m.audio = am.audio;
        m.link = group;
        m.baked.retain(|b| b.path != edit_sequence::LEVELS);
        m.baked.extend(am.baked.iter().filter(|b| b.path == edit_sequence::LEVELS).cloned());
        for (f, af) in [(&mut m.fade_in, am.fade_in), (&mut m.fade_out, am.fade_out)] {
            match (f.as_mut(), af) {
                (Some(f), Some(af)) => f.audio = af.audio,
                (None, Some(mut af)) => {
                    af.video = false;
                    *f = Some(af);
                }
                _ => {}
            }
        }
    }
    c.layers.retain(|l| l.id != aid);
    Ok(())
}

/// `clip.toggleLink` (U in the Edit timeline). Selected clips whose picture and sound
/// are joined in one layer are separated (the sound becomes its own clip and neither follows the
/// other, a grouped clip stays in its group); with none of those, each selected picture-only or
/// sound-only clip with its counterpart of the same source and timing joins back. One undo step.
pub(super) fn toggle_link(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.toggleLink")?;
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lay = edit_sequence::layout(&s.project, comp);
    let joined =
        |id: &LayerId| lay.bar(*id, BarKind::Video).is_some() && lay.bar(*id, BarKind::Audio).is_some() && comp.layer(*id).is_some_and(|l| !l.switches.locked);
    if ids.iter().any(joined) {
        let sel: Vec<u64> = ids.iter().filter(|id| joined(id)).map(|id| id.0).collect();
        // Built as an object (indexing a non-object `p` panicked).
        let mut q = json!({"layers": sel});
        if let Some(c) = p.get("comp") {
            q["comp"] = c.clone();
        }
        return detach(s, &q, "clip.toggleLink", "Link / Unlink Audio and Video", Detach::Unlink);
    }
    // Picture-only clips paired with the sound-only clip of the same source and timing.
    let kind = |l: &Layer| l.clip.as_ref().map(|c| (c.video.is_some(), c.audio.is_some()));
    let same = |v: &Layer, a: &Layer| {
        v.source == a.source && v.start_time == a.start_time && v.in_point == a.in_point && v.out_point == a.out_point && (v.stretch - a.stretch).abs() < 1e-9
    };
    let mut pairs: Vec<(LayerId, LayerId)> = vec![];
    for id in &ids {
        let Some(l) = comp.layer(*id).filter(|l| !l.switches.locked) else { continue };
        let found = match kind(l) {
            Some((true, false)) => comp.layers.iter().find(|o| !o.switches.locked && kind(o) == Some((false, true)) && same(l, o)).map(|o| (l.id, o.id)),
            Some((false, true)) => comp.layers.iter().find(|o| !o.switches.locked && kind(o) == Some((true, false)) && same(o, l)).map(|o| (o.id, l.id)),
            _ => None,
        };
        if let Some(pair) = found
            && !pairs.iter().any(|(v, a)| *v == pair.0 || *a == pair.1)
        {
            pairs.push(pair);
        }
    }
    if pairs.is_empty() {
        return Err(bad("clip.toggleLink", "select a clip with picture and sound, or a picture clip and its separate sound"));
    }
    s.edit("Link / Unlink Audio and Video", None, |proj, st| {
        with_seq(proj, cid, true, |_, c, _| {
            for (v, a) in &pairs {
                join_pair(c, *v, *a)?;
            }
            st.selected_layers = pairs.iter().map(|(v, _)| *v).collect();
            Ok(())
        })
    })?;
    Ok(json!({"layers": pairs.iter().map(|(v, _)| v.0).collect::<Vec<_>>()}))
}

pub(super) fn group(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.group")?;
    let (_, ids) = layers_p(s, p)?;
    if ids.len() < 2 {
        return Err(bad("clip.group", "select two or more clips"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = expand_links(comp, &ids);
    s.edit("Group Clips", None, |proj, _| {
        let link = proj.alloc();
        with_seq(proj, cid, true, |_, c, _| {
            for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                if let Some(m) = l.clip.as_mut() {
                    m.link = Some(link);
                }
            }
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

pub(super) fn ungroup(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.ungroup")?;
    let (_, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = expand_links(comp, &ids);
    s.edit("Ungroup Clips", None, |proj, _| {
        with_seq(proj, cid, true, |_, c, _| {
            for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                if let Some(m) = l.clip.as_mut() {
                    m.link = None;
                }
            }
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

/// Clip volume: `db` (absolute) or `delta` dB on Audio Levels; hand-made level keys move by the
/// same amount, baked fades follow on their own.
pub(super) fn clip_gain(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.gain")?;
    let ids = targets(s, p, cid, "clip.gain")?;
    let (abs, rel) = (f_p(p, "db").filter(|v| v.is_finite()), f_p(p, "delta").filter(|v| v.is_finite()));
    if abs.is_none() && rel.is_none() {
        return Err(bad("clip.gain", "db or delta (dB) required"));
    }
    s.edit("Clip Volume", super::merge_p(p), |proj, _| {
        with_seq(proj, cid, !drag_step(p), |_, c, _| {
            for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                let Some(cur) = level_db(l) else { continue };
                // Hollistic: a relative change as asked: each point and channel stops at its own limit
                // (cut to the static level's room, a clip with volume points hardly moved).
                let d = match (abs, rel) {
                    (Some(a), _) => a.clamp(edit_sequence::SILENT_DB, 24.0) - cur,
                    (None, d) => d.unwrap_or(0.0),
                };
                shift_levels(l, d);
            }
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

/// Mute a clip's audio / hide its picture (the clip's own switch; a track override wins while
/// it lasts).
pub(super) fn clip_switch(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "clip.enable")?;
    let ids = targets(s, p, cid, "clip.enable")?;
    let audio = audio_p(p);
    let on = b_p(p, "on");
    s.edit(if audio { "Clip Audio" } else { "Clip Video" }, None, |proj, _| {
        with_seq(proj, cid, true, |_, c, _| {
            for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id)) {
                let Some(m) = l.clip.as_mut() else { continue };
                let (sw, own) = if audio { (&mut l.switches.audio, &mut m.own_audio) } else { (&mut l.switches.video, &mut m.own_video) };
                match own {
                    Some(v) => *v = on.unwrap_or(!*v),
                    None => *sw = on.unwrap_or(!*sw),
                }
            }
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

/// Select every clip on a track (`lane`, `audio`).
///
/// `all: true` selects on every track; `from` (seconds, or "playhead") keeps the
/// clips that start there or later (Select Clips After Playhead).
pub(super) fn select_track(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "tracks.selectAll")?;
    let audio = audio_p(p);
    let lane = p.get("lane").or(p.get("index")).and_then(Value::as_u64).unwrap_or(0) as u16;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lay = edit_sequence::layout(&s.project, comp);
    let kind = if audio { BarKind::Audio } else { BarKind::Video };
    let all = b_p(p, "all").unwrap_or(false);
    let from = match p.get("from") {
        Some(Value::String(v)) if v == "playhead" => Some(s.time_of(cid)),
        Some(v) => v.as_f64().filter(|v| v.is_finite()).map(Tick::from_seconds_f64),
        None => None,
    };
    let half = Tick(comp.frame_duration().0 / 2);
    let after = |id: LayerId| from.is_none_or(|t| comp.layer(id).is_some_and(|l| l.in_point >= t - half));
    let mut ids: Vec<LayerId> = vec![];
    for b in lay.bars.iter().filter(|b| (all || (b.kind == kind && b.lane == lane)) && after(b.layer)) {
        if !ids.contains(&b.layer) {
            ids.push(b.layer);
        }
    }
    s.state.selected_layers = ids;
    Ok(json!({"layers": s.state.selected_layers.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

/// The Edit timeline's layout, for agents: tracks, and each clip's lanes, times and fades.
///
/// `layers` / `layer` limit it to those clips (the clip inspector asks for one),
/// and each clip also reports `speed` (%), `gain` (dB), the fade curves, `fps` (the footage's
/// rate, null without one), `overridden` / `overrideWhy` (a track holds its Video / Audio
/// switch off) and the `tracks` it sits on.
pub(super) fn info(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "sequence.info")?;
    let only: Option<Vec<LayerId>> = if p.get("layers").is_some() || p.get("layer").is_some_and(|v| !v.is_null()) { Some(layers_p(s, p)?.1) } else { None };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lay = edit_sequence::layout(&s.project, comp);
    let edit = comp.edit.clone().unwrap_or_default();
    // And each track's gain and height.
    let tracks = |t: &[edit_sequence::Track]| {
        t.iter()
            .map(|t| {
                let mut o = json!({"name": t.name, "off": t.off, "solo": t.solo, "locked": t.locked});
                o.as_object_mut().into_iter().for_each(|m| m.extend(effectcraft_project::edit_info::track_extras(t).as_object().cloned().unwrap_or_default()));
                o
            })
            .collect::<Vec<_>>()
    };
    let why = |l: &Layer, audio: bool| {
        edit_sequence::override_of(comp, l, audio)
            .map(|(w, name)| json!({"why": if w == edit_sequence::OverrideWhy::Off { "off" } else { "solo" }, "track": name}))
    };
    let clips: Vec<Value> = comp
        .layers
        .iter()
        .filter(|l| only.as_ref().is_none_or(|o| o.contains(&l.id)))
        .map(|l| {
            let bar = |k| lay.bar(l.id, k).map(|b| json!({"lane": b.lane, "row": b.row, "virtual": b.virtual_lane}));
            let m = l.clip.clone().unwrap_or_default();
            let track = |audio: bool| m.lane(audio).and_then(|i| edit.tracks(audio).get(i as usize)).map(|t| t.name.clone());
            let mut o = json!({
                "layer": l.id.0, "name": l.name, "in": secs(l.in_point), "out": secs(l.out_point),
                "video": bar(BarKind::Video), "audio": bar(BarKind::Audio), "fx": bar(BarKind::Fx),
                "link": m.link, "fadeIn": m.fade_in.map(|f| secs(f.len)), "fadeOut": m.fade_out.map(|f| secs(f.len)),
                "fadeInCurve": m.fade_in.map(|f| f.curve.id()), "fadeOutCurve": m.fade_out.map(|f| f.curve.id()),
                "transition": m.transition_in.map(|t| t.kind.id()),
                // Hollistic (In / Out animations): `{preset, name, duration, feather}` or null.
                "animIn": super::inout::describe(l, edit_sequence::Edge::In),
                "animOut": super::inout::describe(l, edit_sequence::Edge::Out),
                "speed": edit_sequence::speed_percent(l), "gain": edit_sequence::level_db(l),
                "fps": edit_sequence::footage_fps(&s.project, l),
                "overridden": {"video": m.own_video.is_some(), "audio": m.own_audio.is_some()},
                "overrideWhy": {"video": why(l, false), "audio": why(l, true)},
                "tracks": {"video": track(false), "audio": track(true)},
            });
            // The transition's partner and length, the source range, the switches.
            if let Some(m) = o.as_object_mut() {
                m.extend(effectcraft_project::edit_info::clip_extras(comp, l));
            }
            o
        })
        .collect();
    let mut info = json!({
        "comp": cid.0, "master": s.project.settings.master == Some(cid), "duration": secs(comp.duration),
        "ripple": format!("{:?}", edit.ripple).to_lowercase(), "autoCrossfade": edit.auto_crossfade,
        "videoTracks": tracks(&edit.video_tracks), "audioTracks": tracks(&edit.audio_tracks), "clips": clips,
        // The clips with Opacity / Audio Levels keys the bake didn't write (the "keyed" badge).
        "handKeyed": comp.layers.iter().filter(|l| edit_sequence::hand_keyed(l)).map(|l| l.id.0).collect::<Vec<_>>(),
    });
    // The editing defaults, the view, the work area and the gaps.
    if let Some(m) = info.as_object_mut() {
        m.extend(super::super::edit_info::sequence_extras(s, cid, comp));
    }
    Ok(info)
}

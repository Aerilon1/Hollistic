//! The track commands (set, add, delete) (split out of `commands/edit_tracks.rs`; a pure move).

use super::*;

// ---------------------------------------------------------------- tracks

fn track_index(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<(bool, usize)> {
    let audio = audio_p(p);
    let i = p.get("index").and_then(Value::as_u64).ok_or_else(|| bad(cmd, "index: 0-based track index (0 = V1 / A1)"))? as usize;
    let n = s.project.comp(cid).and_then(|c| c.edit.as_ref()).map(|e| e.tracks(audio).len()).unwrap_or(0);
    if i >= n {
        return Err(bad(cmd, format!("no {} track {}", if audio { "audio" } else { "video" }, i + 1)));
    }
    Ok((audio, i))
}

pub(super) fn track_set(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "tracks.set")?;
    let (audio, i) = track_index(s, p, cid, "tracks.set")?;
    let height = match str_p(p, "height") {
        None => None,
        Some("small") => Some(edit_sequence::TrackHeight::Small),
        Some("normal") => Some(edit_sequence::TrackHeight::Normal),
        Some("large") => Some(edit_sequence::TrackHeight::Large),
        Some(_) => return Err(bad("tracks.set", "height: small | normal | large")),
    };
    // Pan, −100 … 100 (audio tracks).
    let pan = f_p(p, "pan").filter(|v| v.is_finite());
    if pan.is_some() && !audio {
        return Err(bad("tracks.set", "pan is for audio tracks"));
    }
    let label = track_label(s, p, cid, audio, i);
    s.edit(&label, sequence_merge(p).as_deref(), |proj, _| {
        let t = proj.comp_mut(cid).and_then(|c| c.edit.as_mut()).and_then(|e| e.tracks_mut(audio).get_mut(i)).ok_or(EngineError::NoComp)?;
        if let Some(n) = str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()) {
            t.name = n.to_string();
        }
        if let Some(b) = b_p(p, "off") {
            t.off = b;
        }
        if let Some(b) = b_p(p, "solo") {
            t.solo = b;
        }
        if let Some(b) = b_p(p, "locked") {
            t.locked = b;
        }
        if let Some(h) = height {
            t.height = h;
        }
        if let Some(g) = f_p(p, "gain").filter(|g| g.is_finite()) {
            t.gain_db = g.clamp(edit_sequence::SILENT_DB, 12.0);
        }
        if let Some(v) = pan {
            t.pan = v.clamp(-100.0, 100.0);
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

/// The undo step's name for `tracks.set` on track `i`: what changed ("Rename Track
/// A2", "Track V1 Height", "Track A1 Volume", "Hide Track V2", "Lock Track A1"…), or "Track
/// Settings" for several fields.
fn track_label(s: &Session, p: &Value, cid: ItemId, audio: bool, i: usize) -> String {
    let name = s
        .project
        .comp(cid)
        .and_then(|c| c.edit.as_ref())
        .and_then(|e| e.tracks(audio).get(i))
        .map(|t| t.name.clone())
        .filter(|n| !n.trim().is_empty())
        .unwrap_or_else(|| format!("{}{}", if audio { "A" } else { "V" }, i + 1));
    let on = |k: &str| b_p(p, k);
    let mut parts: Vec<String> = vec![];
    if str_p(p, "name").is_some_and(|n| !n.trim().is_empty()) {
        parts.push(format!("Rename Track {name}"));
    }
    if let Some(b) = on("off") {
        parts.push(match (audio, b) {
            (false, true) => format!("Hide Track {name}"),
            (false, false) => format!("Show Track {name}"),
            (true, true) => format!("Mute Track {name}"),
            (true, false) => format!("Unmute Track {name}"),
        });
    }
    if let Some(b) = on("solo") {
        parts.push(format!("{} Track {name}", if b { "Solo" } else { "Unsolo" }));
    }
    if let Some(b) = on("locked") {
        parts.push(format!("{} Track {name}", if b { "Lock" } else { "Unlock" }));
    }
    if str_p(p, "height").is_some() {
        parts.push(format!("Track {name} Height"));
    }
    if f_p(p, "gain").is_some_and(f64::is_finite) {
        parts.push(format!("Track {name} Volume"));
    }
    if f_p(p, "pan").is_some_and(f64::is_finite) {
        parts.push(format!("Track {name} Pan"));
    }
    match <[String; 1]>::try_from(parts) {
        Ok([one]) => one,
        Err(_) => "Track Settings".into(),
    }
}

fn sequence_merge(p: &Value) -> Option<String> {
    super::merge_p(p).map(str::to_string)
}

/// Add a track at `at` (default: on top / at the bottom of the audio section); later lanes
/// move up by one.
pub(super) fn track_add(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "tracks.add")?;
    let audio = audio_p(p);
    let at = p.get("at").and_then(Value::as_u64).map(|v| v as u16);
    let idx = s.edit("Add Track", None, |proj, _| {
        with_seq(proj, cid, true, |_, c, _| {
            let e = c.edit.as_mut().ok_or(EngineError::NoComp)?;
            // Chunk E review: lanes a converted composition's clips were just given
            // (`with_seq` persists them; their tracks come with `normalise`, after this) count,
            // so a track added on top goes above them, not between them.
            for (a, v) in c.layers.iter().flat_map(lanes) {
                if a == audio {
                    e.ensure(audio, v);
                }
            }
            let n = e.tracks(audio).len() as u16;
            let at = at.unwrap_or(n).min(n);
            let name = format!("{}{}", if audio { "A" } else { "V" }, n + 1);
            e.tracks_mut(audio).insert(at as usize, edit_sequence::Track::new(&name));
            for l in &mut c.layers {
                if let Some(m) = l.clip.as_mut()
                    && let Some(v) = m.lane(audio)
                    && v >= at
                {
                    m.set_lane(audio, Some(v + 1));
                }
                // A track bus moves with its track.
                if audio
                    && let Some(AudioBus::Track(n)) = l.audio_bus
                    && n >= at
                {
                    l.audio_bus = Some(AudioBus::Track(n.saturating_add(1)));
                }
            }
            Ok(at)
        })
    })?;
    Ok(json!({"index": idx}))
}

/// Delete a track. Its clips go too with `clips: true` (a joined clip loses only that part),
/// otherwise the track must be empty.
pub(super) fn track_delete(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = seq_id(s, p, "tracks.delete")?;
    let (audio, i) = track_index(s, p, cid, "tracks.delete")?;
    let i = i as u16;
    let with_clips = b_p(p, "clips").unwrap_or(false);
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let lay = edit_sequence::layout(&s.project, comp);
    let kind = if audio { BarKind::Audio } else { BarKind::Video };
    let on: Vec<LayerId> = lay.bars.iter().filter(|b| b.kind == kind && b.lane == i).map(|b| b.layer).collect();
    // The caption track whose lane this is: it goes with the lane (else the
    // sync would make a new lane for it).
    let caption_track = if audio { None } else { comp.edit.as_ref().and_then(|e| e.video_tracks.get(i as usize)).and_then(|t| t.captions) };
    if let Some(id) = caption_track
        && !with_clips
    {
        let name = comp.captions.as_ref().and_then(|c| c.track(id)).map(|t| t.name.clone()).unwrap_or_default();
        return Err(bad("tracks.delete", format!("the track holds the captions “{name}” (pass clips: true to delete them)")));
    }
    if !on.is_empty() && !with_clips {
        return Err(bad("tracks.delete", "the track has clips (pass clips: true to delete them too)"));
    }
    if comp.edit.as_ref().is_some_and(|e| e.tracks(audio).len() <= 1) {
        return Err(bad("tracks.delete", "a sequence keeps at least one track of each kind"));
    }
    s.edit("Delete Track", None, |proj, st| {
        with_seq(proj, cid, true, |_, c, _| {
            if let Some(id) = caption_track {
                // As `captions.clear`: the track and its caption layers.
                c.layers.retain(|l| l.caption.as_ref().is_none_or(|m| m.track != id));
                if let Some(cs) = c.captions.as_mut() {
                    cs.tracks.retain(|t| t.id != id);
                }
                if c.captions.as_ref().is_some_and(|cs| cs.tracks.is_empty() && cs.vocabulary.is_empty() && cs.mix.is_none()) {
                    c.captions = None;
                }
            }
            c.layers.retain(|l| {
                // The track's bus goes with it.
                if audio && l.audio_bus == Some(AudioBus::Track(i)) {
                    return false;
                }
                let Some(m) = &l.clip else { return true };
                // A clip with nothing else left goes; a joined clip keeps its other part.
                !(m.lane(audio) == Some(i) && m.lane(!audio).is_none())
            });
            // Buses of the tracks above move down with them.
            for l in c.layers.iter_mut().filter(|_| audio) {
                if let Some(AudioBus::Track(n)) = l.audio_bus
                    && n > i
                {
                    l.audio_bus = Some(AudioBus::Track(n - 1));
                }
            }
            for l in &mut c.layers {
                let Some(m) = l.clip.as_mut() else { continue };
                match m.lane(audio) {
                    Some(v) if v == i => {
                        m.set_lane(audio, None);
                        if audio {
                            l.switches.audio = false;
                            m.own_audio = None;
                        } else {
                            l.switches.video = false;
                            m.own_video = None;
                        }
                    }
                    Some(v) if v > i => m.set_lane(audio, Some(v - 1)),
                    _ => {}
                }
            }
            if let Some(e) = c.edit.as_mut() {
                let t = e.tracks_mut(audio);
                if (i as usize) < t.len() {
                    t.remove(i as usize);
                }
            }
            let alive: Vec<LayerId> = c.layers.iter().map(|l| l.id).collect();
            st.selected_layers.retain(|l| alive.contains(l));
            Ok(())
        })
    })?;
    Ok(Value::Null)
}

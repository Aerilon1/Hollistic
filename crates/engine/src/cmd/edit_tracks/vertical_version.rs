//! `sequence.makeVersion`: a 9:16 / 1:1 / 4:5 copy of a sequence in one step.
//!
//! Duplicates the sequence ("<name> 9x16"), gives the copy the new aspect and reframes its clips
//! (`layer.autoReframe`'s `makeSequence`, punch-ins kept), puts its caption tracks in the platform's
//! safe zone and makes clips added to it later fill the frame. The original is untouched; one undo
//! step; on an error nothing is left behind.

use std::sync::Arc;

use effectcraft_effects::autoreframe as fx;
use effectcraft_project::captions::SafeZone;
use serde_json::{Value, json};

use super::{bad, str_p};
use crate::{EngineError, Result, Session};

/// The aspects a version can be made in, with the name suffix each gets.
pub(crate) const VERSIONS: [(&str, &str); 3] = [("9:16", "9x16"), ("1:1", "1x1"), ("4:5", "4x5")];

pub(super) fn make_version(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "sequence.makeVersion";
    let cid = super::seq_id(s, p, CMD)?;
    let aspect = str_p(p, "aspect").ok_or_else(|| bad(CMD, "missing `aspect`: 9:16 | 1:1 | 4:5"))?;
    let (_, suffix) = *VERSIONS.iter().find(|(a, _)| *a == aspect).ok_or_else(|| bad(CMD, format!("aspect: 9:16 | 1:1 | 4:5, not `{aspect}`")))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if fx::aspect_index(comp.width as f64, comp.height as f64) == fx::ASPECTS.iter().position(|a| *a == aspect).map_or(u32::MAX, |i| i as u32) {
        return Err(bad(CMD, format!("the sequence is already {aspect}")));
    }
    // The 9:16 platforms' overlays are what the safe zone is for; the other shapes keep the placement.
    // Checked here, before the copy exists (it failed after the reframe).
    let zone = match str_p(p, "safeZone") {
        Some(z) if SafeZone::from_id(z).is_none() => return Err(bad(CMD, format!("safeZone: none|tiktok|reels|shorts, not `{z}`"))),
        Some(z) => Some(z.to_string()),
        None if aspect == "9:16" => Some("tiktok".to_string()),
        None => None,
    };
    let base = s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let name = s.project.unique_item_name(&format!("{base} {suffix}"), |_| false);
    // A failure puts the project, the whole history and the editor state back
    // as they were (as `engine.batch` does). Undoing the folded step lost the user's redo (moved to
    // a History-panel branch by the first sub-step) and the oldest undo steps each sub-step trimmed
    // at the undo-levels limit.
    let (snap, history, state) = (s.project.clone(), s.history.clone(), s.state.clone());
    let event_mark = s.events.len();
    let r = build(s, p, cid, aspect, &name, zone.as_deref());
    if r.is_err() && !Arc::ptr_eq(&s.project, &snap) {
        let edited = crate::commands::text_edit::active_editor_snapshot(s);
        s.project = snap.clone();
        s.history = history.clone();
        s.state = state;
        s.events.truncate(event_mark);
        s.sanitize_after_replacement(edited.as_ref());
        s.bump();
    }
    let (copy, reframed) = r?;
    s.fold_undo(&format!("Make {aspect} Version"), &snap, history);
    s.open_comp(copy);
    let mut out = json!({"sequence": copy.0, "name": name});
    // What the reframe is missing (the face model), for the UI to offer it.
    if let Some(m) = reframed.get("missing") {
        out["missing"] = m.clone();
    }
    Ok(out)
}

fn build(
    s: &mut Session,
    p: &Value,
    cid: effectcraft_project::ItemId,
    aspect: &str,
    name: &str,
    zone: Option<&str>,
) -> Result<(effectcraft_project::ItemId, Value)> {
    let r = s.execute("project.duplicate", json!({"items": [cid.0]}))?;
    let copy = r["items"]
        .get(0)
        .and_then(Value::as_u64)
        .map(effectcraft_project::ItemId)
        .ok_or_else(|| EngineError::Other("the sequence could not be copied".into()))?;
    s.edit("Rename", None, |proj, _| {
        proj.item_mut(copy).ok_or(EngineError::NoComp)?.name = name.to_string();
        if let Some(e) = proj.comp_mut(copy).and_then(|c| c.edit.as_mut()) {
            e.fill_clips = true; // clips added later fill the new frame
        }
        // A clip already reframed (for another shape) is reframed afresh for this one:
        // its Auto Reframe goes from the copy (it refused the clip, naming an internal command).
        if let Some(c) = proj.comp_mut(copy) {
            for l in &mut c.layers {
                if let Some(fx) = l.props.sub_mut("effects") {
                    fx.children.retain(|ch| ch.as_group().is_none_or(|g| !effectcraft_cuts::detect::is_reframe(g)));
                }
            }
        }
        Ok(())
    })?;
    // Only the tracks shown are laid out for the new shape (stacked, sized for it); hidden
    // ones stay hidden (their caption lanes too). They all used to get the same placement and
    // landed on top of one another.
    let from = s.project.comp(copy).map(|c| (c.width, c.height)).unwrap_or((1920, 1080));
    let ratio = fx::ASPECTS.iter().position(|a| *a == aspect).map_or(1.0, |i| fx::aspect_ratio(i as u32));
    let to = crate::commands::reframe::sequence_size_for(from.0, from.1, ratio);
    let zone = zone.and_then(SafeZone::from_id).unwrap_or(SafeZone::None);
    // Reframe the copy: only video clips take part, so a sequence of stills or titles is refused here.
    let mut rp = json!({"comp": copy.0, "scope": "all", "makeSequence": aspect});
    for k in ["subject", "objectClass", "tracking", "analyze", "wait"] {
        if let (Some(v), Some(m)) = (p.get(k), rp.as_object_mut()) {
            m.insert(k.into(), v.clone());
        }
    }
    let r = s.execute("layer.autoReframe", rp)?;
    // After the resize (which moves the caption layers, and the sync took that move for a
    // hand-placed caption, writing over the placement): an edit that can't fail once the copy is
    // there, so no job runs for a copy taken back.
    if s.project.comp(copy).is_some_and(|c| c.captions.as_ref().is_some_and(|c| !c.tracks.is_empty())) {
        s.edit("Caption Layout", None, |proj, st| {
            st.captions_quiet = true;
            let comp = proj.comp_mut(copy).ok_or(EngineError::NoComp)?;
            let lanes_off: Vec<u64> =
                comp.edit.as_ref().map(|e| e.video_tracks.iter().filter(|t| t.off).filter_map(|t| t.captions).collect()).unwrap_or_default();
            let mut hidden: Vec<u64> = vec![];
            if let Some(caps) = comp.captions.as_mut() {
                for t in &mut caps.tracks {
                    t.video_off |= lanes_off.contains(&t.id);
                    if t.video_off {
                        hidden.push(t.id);
                    }
                }
                effectcraft_captions::version::lay_out(&mut caps.tracks, &|t| !t.video_off, from, to, zone);
            }
            if let Some(e) = comp.edit.as_mut() {
                e.video_tracks.iter_mut().filter(|t| t.captions.is_some_and(|c| hidden.contains(&c))).for_each(|t| t.off = true);
            }
            Ok(())
        })?;
    }
    super::adjustment::cover_frame(s, copy)?; // Adjustment clips still cover the new frame
    Ok((copy, r))
}

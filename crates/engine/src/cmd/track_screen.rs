//! The Tracker panel's screen replacement helper: `track.retrackFromHere` (re-place
//! a point at the playhead and analyse forward from there) and `track.replaceScreen` (apply a
//! Perspective / Affine track as a Corner Pin on the replacement layer, one undo step). The
//! automatic Motion Target and the quality strip's data are in `effectcraft_project::track_screen`.

use effectcraft_project::track_screen::effective_target;
use effectcraft_project::tracking::TrackKind;
use serde_json::json;

use super::track::{analysis_times, analyze, current, has_track, set_point, tracker_mut};
use super::{CommandSpec, bad, layer_mut, resolve_layer};
use crate::tracking::{Dims, Direction};
use crate::{EngineError, Result, Session, cmd};

type V = serde_json::Value;

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "track.retrackFromHere",
            "Re-track from Here",
            [],
            None,
            "{layer?, tracker?, point? (1-based), center?: [x,y], move?: [dx,dy], featureSize?, searchOffset?, searchSize?, attachOffset?, wait?}",
            has_track,
            retrack
        ),
        cmd!(
            "track.replaceScreen",
            "Replace Screen",
            [],
            None,
            "{layer?, tracker?, replacement?: layer (default: the layer above the tracked layer)}",
            has_track,
            replace_screen
        ),
    ]
}

/// Keys of the points' tracked channels (the ones an analysis writes).
const TRACKED: [&str; 3] = ["featureCenter", "confidence", "attachPoint"];

/// Re-place the selected point at the playhead (when a position is given) and analyse forward from
/// there: the keys after the playhead are dropped first, so a track that stopped early leaves no
/// stale tail; the ones at and before it stay.
fn retrack(s: &mut Session, p: &V) -> Result<V> {
    let (cid, lid, uid) = current(s, p, "track.retrackFromHere")?;
    if s.is_tracking() {
        return Err(bad("track.retrackFromHere", "wait for the analysis to finish"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let now = comp.frame_rate.snap_nearest(s.time_of(cid));
    if analysis_times(comp, layer, Direction::Forward, now, None, None).len() < 2 {
        return Err(bad("track.retrackFromHere", "nothing to analyze after the playhead (at the layer's end)"));
    }
    let lt0 = layer.layer_time(now);
    let moves = ["center", "move", "featureSize", "searchOffset", "searchSize", "attachOffset"].iter().any(|k| p.get(*k).is_some());
    if moves {
        let mut q = p.clone();
        q["layer"] = json!(lid.0);
        q["tracker"] = json!(uid);
        q["time"] = json!(now.seconds());
        set_point(s, &q)?;
    }
    s.edit("Re-track from Here", None, |proj, _| {
        let g = tracker_mut(proj, cid, lid, uid)?;
        for c in &mut g.children {
            if let effectcraft_project::Node::Group(tp) = c {
                for m in TRACKED {
                    if let Some(pr) = tp.get_mut(m) {
                        pr.keys.retain(|k| k.time <= lt0);
                    }
                }
            }
        }
        Ok(())
    })?;
    let q = json!({"layer": lid.0, "tracker": uid, "direction": "forward", "start": now.seconds(), "wait": p.get("wait").cloned().unwrap_or(json!(false))});
    let mut out = analyze(s, &q)?;
    out["from"] = json!(now.seconds());
    Ok(out)
}

/// Corner-pin the replacement onto the tracked screen: `replacement` (a layer) or, by default, the
/// tracker's Motion Target (the layer above while it is automatic). One undo step; an explicit
/// replacement also becomes the tracker's Motion Target.
fn replace_screen(s: &mut Session, p: &V) -> Result<V> {
    let (cid, lid, uid) = current(s, p, "track.replaceScreen")?;
    if s.is_tracking() {
        return Err(bad("track.replaceScreen", "wait for the analysis to finish"));
    }
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let (_, st) = layer.tracker(uid).ok_or_else(|| bad("track.replaceScreen", "no tracker"))?;
    if !matches!(st.kind, TrackKind::Perspective | TrackKind::Affine) {
        return Err(bad("track.replaceScreen", "Replace Screen needs a Perspective or Affine track (Track Type)"));
    }
    let explicit = match p.get("replacement") {
        None | Some(V::Null) => None,
        Some(v) => Some(resolve_layer(comp, v).ok_or_else(|| bad("track.replaceScreen", format!("no layer {v}")))?),
    };
    let replacement = explicit
        .or_else(|| effective_target(comp, layer, uid))
        .ok_or_else(|| bad("track.replaceScreen", "no layer above the tracked layer: add the replacement or pass `replacement`"))?;
    if replacement == lid {
        return Err(bad("track.replaceScreen", "the replacement must be another layer than the tracked one"));
    }
    let n = s.edit("Replace Screen", None, |proj, _| {
        if explicit.is_some() {
            if let Some(st) = tracker_mut(proj, cid, lid, uid)?.tracker_settings_mut() {
                st.target = Some(replacement);
            }
            layer_mut(proj, cid, lid)?.set_auto_target(uid, false);
        }
        let n = crate::tracking::apply(proj, cid, lid, uid, Dims::XY).map_err(|e| bad("track.replaceScreen", e))?;
        repin(layer_mut(proj, cid, replacement)?);
        Ok(n)
    })?;
    Ok(json!({"frames": n, "replacement": replacement.0}))
}

/// Replace Screen again (after Re-track from Here) re-pins: Apply adds a new
/// Corner Pin at the end of the effects, so when the layer had one already its corner keys move into
/// that first one and the new one goes; two pins stacked would distort the replacement twice.
fn repin(layer: &mut effectcraft_project::Layer) {
    const CORNER_PIN: &str = "ec.distort.cornerpin";
    let Some(fx) = layer.props.sub_mut("effects") else { return };
    let pins: Vec<usize> =
        fx.children.iter().enumerate().filter(|(_, c)| matches!(c, effectcraft_project::Node::Group(g) if g.match_id == CORNER_PIN)).map(|(i, _)| i).collect();
    let (Some(&first), Some(&last)) = (pins.first(), pins.last()) else { return };
    if first == last || last + 1 != fx.children.len() {
        return;
    }
    let effectcraft_project::Node::Group(new) = fx.children.remove(last) else { return };
    let Some(effectcraft_project::Node::Group(old)) = fx.children.get_mut(first) else { return };
    for m in ["ul", "ur", "ll", "lr"] {
        if let (Some(to), Some(from)) = (old.get_mut(m), new.get(m)) {
            to.keys = from.keys.clone();
            to.value = from.value.clone();
        }
    }
}

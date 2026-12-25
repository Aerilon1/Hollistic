//! Hollistic: `track.follow` and the menus' `track.followObject` (Clip ▸ Follow an Object...).
//! The runtime (applying the track when the analysis ends, one undo step) is
//! `analysis/track_follow.rs`.

use effectcraft_geom::vec2;
use effectcraft_project::{Comp, Layer, LayerId, LayerSource};
use effectcraft_render::EvalCtx;
use effectcraft_time::Tick;
use serde_json::json;

use super::{V, analyze, create_tracker, set_point, trackable};
use crate::analysis::track_follow::FollowJob;
use crate::cmd::{b_p, bad, has_comp, layer_p, resolve_layer};
use crate::{EngineError, Result, Session};

const CMD: &str = "track.follow";

/// A clip that can be made to follow something: a title or text, a sticker (shape or emoji text),
/// a still image, a shape, a colour clip or a group of them.
pub(crate) fn can_follow(project: &effectcraft_project::Project, l: &Layer) -> bool {
    let still = |item| matches!(project.item(item).map(|i| &i.kind), Some(effectcraft_project::ItemKind::Footage(f)) if f.kind == effectcraft_project::FootageKind::Still);
    l.has_video()
        && l.caption.is_none()
        && match l.source {
            LayerSource::Text | LayerSource::Shape | LayerSource::Solid { .. } | LayerSource::Comp { .. } => true,
            LayerSource::Footage { item } => still(item),
            _ => false,
        }
}

/// The clips under `follower` at `t` with a picture to follow something in, topmost first.
pub(crate) fn sources(comp: &Comp, follower: LayerId, t: Tick) -> Vec<LayerId> {
    let Some(i) = comp.layers.iter().position(|l| l.id == follower) else { return vec![] };
    comp.layers.iter().skip(i + 1).filter(|l| trackable(l) && l.is_active_at(t) && l.caption.is_none()).map(|l| l.id).collect()
}

/// Enabled check of Follow an Object: one clip that can follow is selected and a clip under it is
/// at the playhead.
pub(crate) fn can_follow_selected(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    let c = s.active_comp().ok_or("no timeline is open")?;
    let Some(l) = s.state.selected_layers.first().and_then(|l| c.layer(*l)) else { return Err("select a text, sticker, image or shape clip".into()) };
    if !can_follow(&s.project, l) {
        return Err("select a text, sticker, image or shape clip".into());
    }
    if s.is_tracking() {
        return Err("a track analysis is running".into());
    }
    let t = c.frame_rate.snap_nearest(s.time());
    if sources(c, l.id, t).is_empty() {
        return Err("there is no clip with a picture under it at the playhead".into());
    }
    Ok(())
}

/// `track.followObject` (Clip ▸ Follow an Object...): the viewer asks for a box around the object
/// (and first which clip, when several are under the selected one). The frontend gets
/// `{comp, layer, sources: [{layer, name}]}`, topmost first.
pub(crate) fn open_pick(s: &mut Session, _p: &V) -> Result<V> {
    can_follow_selected(s).map_err(|e| bad("track.followObject", e))?;
    let cid = s.active_comp_id().ok_or(EngineError::NoComp)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let fid = s.state.selected_layers.first().copied().ok_or_else(|| bad("track.followObject", "select a clip"))?;
    let t = comp.frame_rate.snap_nearest(s.time());
    let list: Vec<V> = sources(comp, fid, t).iter().filter_map(|id| comp.layer(*id)).map(|l| json!({"layer": l.id.0, "name": l.name})).collect();
    super::frontend(s, "track.followObject", &json!({"comp": cid.0, "layer": fid.0, "sources": list}))
}

/// `[x0, y0, x1, y1]` (finite numbers) from `box`.
fn box_p(p: &V) -> Result<[f64; 4]> {
    let a = p.get("box").and_then(V::as_array).ok_or_else(|| bad(CMD, "missing `box`: [x0, y0, x1, y1] in timeline pixels around the object"))?;
    let n: Vec<f64> = a.iter().filter_map(V::as_f64).filter(|v| v.is_finite()).collect();
    match n.as_slice() {
        [x0, y0, x1, y1] => Ok([x0.min(*x1), y0.min(*y1), x0.max(*x1), y0.max(*y1)]),
        _ => Err(bad(CMD, "`box` must be four numbers: [x0, y0, x1, y1]")),
    }
}

/// `track.follow`: make `layer` follow what is inside `box` in `source` from the playhead on.
pub(crate) fn follow(s: &mut Session, p: &V) -> Result<V> {
    if s.is_tracking() {
        return Err(bad(CMD, "a track analysis is running: wait for it or stop it first"));
    }
    let (cid, fid) = layer_p(s, p, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let follower = comp.layer(fid).ok_or(EngineError::NoComp)?;
    if follower.switches.locked {
        return Err(bad(CMD, "the clip is locked"));
    }
    if !can_follow(&s.project, follower) {
        return Err(bad(CMD, "only a text, sticker, image or shape clip can follow an object"));
    }
    let now = comp.frame_rate.snap_nearest(s.time_of(cid));
    let source = match p.get("source") {
        Some(v) => resolve_layer(comp, v).ok_or_else(|| bad(CMD, format!("no clip {v}")))?,
        None => sources(comp, fid, now).first().copied().ok_or_else(|| bad(CMD, "there is no clip with a picture under it at the playhead"))?,
    };
    let src = comp.layer(source).ok_or_else(|| bad(CMD, "no clip to follow"))?;
    if source == fid {
        return Err(bad(CMD, "a clip can't follow something in itself: pick the clip under it"));
    }
    if !trackable(src) {
        return Err(bad(CMD, format!("`{}` has no picture to follow something in", src.name)));
    }
    if !src.is_active_at(now) || !follower.is_active_at(now) {
        return Err(bad(CMD, "put the playhead where both clips are"));
    }
    let [x0, y0, x1, y1] = box_p(p)?;
    if x1 - x0 < 4.0 || y1 - y0 < 4.0 {
        return Err(bad(CMD, "draw a bigger box around the object"));
    }
    // The box in the clip's own pixels (where the tracker works) at the playhead.
    let ctx = EvalCtx::new(&s.project, cid, comp, now);
    let inv = ctx.layer_to_comp(src).0.inverse().ok_or_else(|| bad(CMD, "the clip to follow is squashed flat"))?;
    let corners = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|c| inv.apply(vec2(c[0], c[1])));
    let (lx0, lx1) = corners.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), c| (a.min(c.x), b.max(c.x)));
    let (ly0, ly1) = corners.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), c| (a.min(c.y), b.max(c.y)));
    let center = [(lx0 + lx1) / 2.0, (ly0 + ly1) / 2.0];
    let feature = [(lx1 - lx0).clamp(8.0, 4096.0), (ly1 - ly0).clamp(8.0, 4096.0)];
    // Room for the object to move between two frames.
    let search = [feature[0] * 2.0 + 48.0, feature[1] * 2.0 + 48.0];
    // The follower keeps its place at the playhead: the attach point is where its anchor is now.
    let anchor = follower.transform().map(|tr| ctx.v3(follower, tr, "anchor", [0.0; 3])).unwrap_or([0.0; 3]);
    let at = ctx.layer_to_comp(follower).0.apply(vec2(anchor[0], anchor[1]));
    let at = inv.apply(at);
    let offset = [at.x - center[0], at.y - center[1]];
    let end = follower.out_point.min(src.out_point) - comp.frame_duration();
    if end <= now {
        return Err(bad(CMD, "there is nothing after the playhead to follow: move it earlier"));
    }
    let wait = b_p(p, "wait").unwrap_or(false) || s.offloads();
    let snap = s.project.clone();
    let history = s.history.clone();
    let made = (|| -> Result<u64> {
        let r = create_tracker(s, &json!({"comp": cid.0, "layer": source.0, "kind": "transform", "target": fid.0}), CMD)?;
        let uid = r["tracker"].as_u64().ok_or_else(|| bad(CMD, "no tracker was made"))?;
        let at = json!({"comp": cid.0, "layer": source.0, "tracker": uid, "point": 1, "time": now.seconds()});
        let mut q = at.clone();
        q["center"] = json!(center);
        q["featureSize"] = json!(feature);
        q["searchOffset"] = json!([0.0, 0.0]);
        q["searchSize"] = json!(search);
        q["attachOffset"] = json!(offset);
        set_point(s, &q)?;
        Ok(uid)
    })();
    s.follow_failed = None;
    let uid = match made {
        Ok(u) => u,
        Err(e) => {
            s.abandon_follow(&snap, history);
            return Err(e);
        }
    };
    // The follower stays the selected clip.
    s.state.selected_layers = vec![fid];
    s.follow = Some(FollowJob { comp: cid, source, tracker: uid, follower: fid, snap: snap.clone(), history: history.clone(), analysed: s.project.clone() });
    let r = analyze(
        s,
        &json!({"comp": cid.0, "layer": source.0, "tracker": uid, "direction": "forward", "start": now.seconds(), "end": end.seconds(), "wait": wait}),
    );
    let r = match r {
        Ok(r) => r,
        Err(e) => {
            s.abandon_follow(&snap, history);
            return Err(e);
        }
    };
    // A waited follow that ended without landing is an error, not an `ok`.
    let running = s.following().is_some();
    if !running && let Some(why) = s.follow_failed.take() {
        return Err(bad(CMD, why));
    }
    Ok(json!({"layer": fid.0, "source": source.0, "tracker": uid, "frames": r["frames"], "running": running}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_project::{Footage, FootageKind, ItemId};
    use effectcraft_render::{FootageSource, Image};
    use effectcraft_time::{FrameRate, Tick};
    use std::sync::Arc;

    struct Missing;
    impl FootageSource for Missing {
        fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
            None
        }
    }

    struct MemImp;
    impl crate::Importer for MemImp {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            Ok(Footage {
                path: path.into(),
                kind: FootageKind::Video,
                width: 160,
                height: 120,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(2.0),
                has_video: true,
                has_audio: false,
                loop_count: 1,
                ..Default::default()
            })
        }
    }

    #[test]
    fn a_waited_follow_that_fails_is_an_error() {
        let mut s = Session { footage: Arc::new(Missing), importer: Some(Arc::new(MemImp)), ..Default::default() };
        s.execute("comp.new", json!({"name": "F", "width": 160, "height": 120, "frameRate": 30, "duration": 2})).unwrap();
        let item = s.execute("file.import", json!({"paths": ["/m/miss.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
        s.execute("layer.addItem", json!({"item": item})).unwrap();
        let solid = s.execute("layer.newSolid", json!({"color": "#ffffff", "width": 20, "height": 20})).unwrap()["layer"].as_u64().unwrap();
        s.execute("time.set", json!({"time": 0.0})).unwrap();
        let steps = s.history.undo.len();
        let e = s.execute("track.follow", json!({"layer": solid, "box": [60, 40, 100, 80], "wait": true})).unwrap_err().to_string();
        assert!(e.contains("Follow an Object"), "{e}");
        assert!(s.following().is_none());
        assert_eq!(s.history.undo.len(), steps);
    }
}

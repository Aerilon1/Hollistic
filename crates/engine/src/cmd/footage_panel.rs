//! The Footage panel (double-click footage in the Project panel): plays a footage item on its own
//! time ruler, marks In and Out points in source time, and edits the marked range into the active
//! composition with **Overlay Edit** (a new layer at the current time, on top) or **Ripple Insert
//! Edit** (the same, after pushing later layers — and the later part of layers crossing the
//! current time — back by the clip's duration).

use effectcraft_project::{ItemId, ItemKind, LayerSource, build};
use effectcraft_time::Tick;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::footage_marks::can_mark;
use super::{CommandSpec, bad, comp_id, f_p};
use crate::{EngineError, Result, Session, cmd};

/// What the Footage panel shows (source time).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FootageView {
    pub item: ItemId,
    pub time: Tick,
    #[serde(default)]
    pub in_point: Option<Tick>,
    #[serde(default)]
    pub out_point: Option<Tick>,
}

pub(super) fn footage_item(s: &Session, p: &Value, cmd: &str) -> Result<ItemId> {
    let id = match p.get("item") {
        Some(Value::Number(n)) => n.as_u64().map(ItemId),
        Some(Value::String(name)) => s.project.find_by_name(name).map(|i| i.id),
        _ => s.state.footage_panel.as_ref().map(|f| f.item).or_else(|| s.state.project_selection.first().copied()),
    }
    .ok_or_else(|| bad(cmd, "no footage: pass `item` or open one in the Footage panel"))?;
    match s.project.item(id).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if f.kind != effectcraft_project::FootageKind::Data => Ok(id),
        Some(ItemKind::Solid(_)) => Ok(id),
        _ => Err(bad(cmd, format!("item {} is not footage", id.0))),
    }
}

/// Source duration and frame rate of a footage / solid item (stills: `None`).
fn source_timing(s: &Session, item: ItemId) -> (Option<Tick>, effectcraft_time::FrameRate) {
    match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if f.kind != effectcraft_project::FootageKind::Still && f.duration > Tick::ZERO => (Some(f.duration), f.frame_rate),
        Some(ItemKind::Footage(f)) => (None, f.frame_rate),
        _ => (None, s.active_comp().map(|c| c.frame_rate).unwrap_or(effectcraft_time::FrameRate::FPS_30)),
    }
}

/// The Footage panel's current time: footage shows its timecode (Start Timecode), anything else
/// time from 0.
pub fn timecode(item: Option<&effectcraft_project::Item>, fr: effectcraft_time::FrameRate, frame: i64) -> String {
    match item.map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => f.timecode(frame),
        _ => effectcraft_time::format_timecode_ae(frame, fr, false),
    }
}

/// The frame the Footage panel shows: footage `f` at source time `t`, with its Cineon Settings
/// applied.
pub fn frame(s: &Session, item: ItemId, f: &effectcraft_project::Footage, t: Tick) -> Option<std::sync::Arc<effectcraft_raster::Image>> {
    s.footage.frame(item, f, t).map(|img| effectcraft_render::cineon_frame(img, f))
}

pub(super) fn source_time(s: &Session, p: &Value, item: ItemId) -> Option<Tick> {
    let (_, fr) = source_timing(s, item);
    if let Some(t) = f_p(p, "time") {
        return Some(fr.snap_nearest(Tick::from_seconds_f64(t.max(0.0))));
    }
    p.get("frame").and_then(Value::as_i64).map(|f| fr.tick_of(f.max(0)))
}

fn open(s: &mut Session, p: &Value) -> Result<Value> {
    // File ▸ Trim… opens the footage selected in the Project panel, not the one the
    // Footage panel showed last.
    let item = match selected_footage(s) {
        Some(id) if p.get("item").is_none() => id,
        _ => footage_item(s, p, "footage.open")?,
    };
    if s.state.footage_panel.as_ref().is_none_or(|f| f.item != item) {
        // A subclip opens at its In point.
        let time = super::footage_marks::open_time(&s.project, item);
        s.state.footage_panel = Some(FootageView { item, time, in_point: None, out_point: None });
    }
    // The item's saved marks.
    super::footage_marks::sync_view(s);
    s.events.push(crate::Event::Frontend { command: "window.panel".into(), params: json!({"panel": "footage"}) });
    Ok(json!(s.state.footage_panel))
}

/// Match Frame (F in Edit view): opens the source of the clip under the
/// playhead at the very frame shown there, its In and Out marks as they were. The clip: `layer`, else
/// a selected one under the playhead, else the topmost picture there, else the topmost sound. Footage
/// and solids open in the Footage panel; a nested composition can't show there, so it opens itself.
fn match_frame(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "clip.matchFrame";
    let cid = comp_id(s, p)?;
    let time = super::time_p(s, p, s.project.comp(cid));
    let (lid, item, source) = {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let here = |l: &&effectcraft_project::Layer| {
            l.in_point <= time && time < l.out_point && l.source.item().is_some() && !effectcraft_project::edit_sequence::is_bus(l)
        };
        let layer = if p.get("layer").is_some() {
            let (_, id) = super::layer_p(s, p, CMD)?;
            comp.layer(id).filter(here).ok_or_else(|| bad(CMD, "the playhead is not on that clip, or it has no source"))?
        } else {
            let sel = &s.state.selected_layers;
            let shows = |l: &&effectcraft_project::Layer| l.switches.video && effectcraft_project::edit_sequence::source_has_video(&s.project, l);
            (comp.layers.iter().filter(here).find(|l| sel.contains(&l.id)))
                .or_else(|| comp.layers.iter().filter(here).find(shows))
                .or_else(|| comp.layers.iter().find(here))
                .ok_or_else(|| bad(CMD, "no clip with a source under the playhead"))?
        };
        let item = layer.source.item().ok_or_else(|| bad(CMD, "the clip has no source"))?;
        let mut ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, time);
        ctx.expr = s.expr.as_deref();
        (layer.id, item, ctx.nested_time(layer))
    };
    if s.project.comp(item).is_some() {
        s.open_comp(item);
        s.set_time(source.max(Tick::ZERO));
        return Ok(json!({"layer": lid.0, "comp": item.0, "time": s.time().seconds()}));
    }
    // Looped footage (Interpret Footage ▸ Loop) plays its one length again.
    let source = match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if f.play_duration() > Tick::ZERO => Tick(source.0.rem_euclid(f.play_duration().0)),
        _ => source,
    };
    let (dur, fr) = source_timing(s, item);
    // A still has one frame.
    let frame = if dur.is_some() { effectcraft_render::frame_position(source, fr).0 } else { 0 };
    // With duplicate frames removed (Interpret Footage) the kept frames play back to back.
    let frame = match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => match &f.dedup {
            Some(d) if !d.timed && !d.kept.is_empty() => usize::try_from(frame).ok().and_then(|i| d.kept.get(i)).map_or(frame, |k| i64::from(*k)),
            _ => frame,
        },
        _ => frame,
    };
    open(s, &json!({"item": item.0}))?;
    set_time(s, &json!({"frame": frame}))?;
    Ok(json!({"layer": lid.0, "item": item.0, "frame": frame, "time": s.state.footage_panel.as_ref().map(|v| v.time.seconds())}))
}

fn view_mut<'a>(s: &'a mut Session, cmd: &str) -> Result<&'a mut FootageView> {
    s.state.footage_panel.as_mut().ok_or_else(|| bad(cmd, "the Footage panel shows no footage (footage.open)"))
}

fn clamp_time(s: &Session, item: ItemId, t: Tick) -> Tick {
    let (dur, fr) = source_timing(s, item);
    match dur {
        Some(d) => t.clamp(Tick::ZERO, (d - fr.frame_duration()).max(Tick::ZERO)),
        None => t.max(Tick::ZERO),
    }
}

fn set_time(s: &mut Session, p: &Value) -> Result<Value> {
    let item = view_mut(s, "footage.setTime")?.item;
    let t = source_time(s, p, item).ok_or_else(|| bad("footage.setTime", "missing `time` or `frame`"))?;
    let t = clamp_time(s, item, t);
    view_mut(s, "footage.setTime")?.time = t;
    Ok(json!(t.seconds()))
}

fn set_mark(s: &mut Session, p: &Value, out: bool) -> Result<Value> {
    let c = if out { "footage.setOut" } else { "footage.setIn" };
    // Footage with a duration keeps its marks in the project (undoable, saved).
    let item = footage_item(s, p, c)?;
    if let Some(r) = super::footage_marks::set_mark(s, p, item, out, c)? {
        return Ok(r);
    }
    let v = view_mut(s, c)?.clone();
    let t = source_time(s, p, v.item).unwrap_or(v.time);
    let t = clamp_time(s, v.item, t);
    let (_, fr) = source_timing(s, v.item);
    let view = view_mut(s, c)?;
    if out {
        // The Out point marks the last frame shown: the range ends after it.
        let end = t + fr.frame_duration();
        view.out_point = Some(end);
        if view.in_point.is_some_and(|i| i >= end) {
            view.in_point = None;
        }
    } else {
        view.in_point = Some(t);
        if view.out_point.is_some_and(|o| o <= t) {
            view.out_point = None;
        }
    }
    Ok(json!(s.state.footage_panel))
}

fn clear_marks(s: &mut Session, p: &Value) -> Result<Value> {
    // Saved marks.
    if super::footage_marks::clear(s, footage_item(s, p, "footage.clearInOut")?)? {
        return Ok(Value::Null);
    }
    let v = view_mut(s, "footage.clearInOut")?;
    v.in_point = None;
    v.out_point = None;
    Ok(Value::Null)
}

/// Overlay / Ripple Insert Edit of the marked range at the comp's current time.
fn edit_into_comp(s: &mut Session, p: &Value, ripple: bool) -> Result<Value> {
    let c = if ripple { "footage.rippleInsertEdit" } else { "footage.overlayEdit" };
    let item = footage_item(s, p, c)?;
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?.clone();
    // The item's saved marks when the panel shows other footage.
    let view = s.state.footage_panel.clone().filter(|v| v.item == item).or_else(|| super::footage_marks::view_of(&s.project, item));
    let (dur, _) = source_timing(s, item);
    let src_in = f_p(p, "in").map(Tick::from_seconds_f64).or(view.as_ref().and_then(|v| v.in_point)).unwrap_or(Tick::ZERO);
    let fr = comp.frame_rate;
    let at = fr.snap_nearest(f_p(p, "at").map(Tick::from_seconds_f64).unwrap_or_else(|| s.time_of(cid))).max(Tick::ZERO);
    // In a sequence the playhead can't pass the last frame, so there it means "after the last clip".
    let at = if comp.edit.is_some() && p.get("at").is_none() { sequence_insert_time(&comp, at) } else { at };
    let given_out = f_p(p, "out").map(Tick::from_seconds_f64).or(view.as_ref().and_then(|v| v.out_point)).or(dur);
    let src_out = given_out.unwrap_or(src_in + (comp.duration - at));
    if src_out <= src_in {
        return Err(bad(c, "the Out point must be after the In point"));
    }
    // In a sequence the edit is a clip: its tracks, links, locks and ripple apply (`clip.add`).
    if comp.edit.is_some() {
        let mode = if ripple { "insert" } else { "overwrite" };
        let mut q = json!({"comp": cid.0, "item": item.0, "time": at.seconds(), "in": src_in.seconds(), "mode": mode});
        // Hollistic: a still without an Out point takes the still duration (`clip.add`'s `out` now sets
        // a still's length, and the fallback above is the rest of the composition).
        if given_out.is_some() {
            q["out"] = json!(src_out.seconds());
        }
        let r = s.execute("clip.add", q)?;
        // The playhead goes to the new clip's end, so a string-out inserts in order (time isn't undo state).
        // The clip's own end (`clip.add` cuts a still or a range to the source's length).
        let len = fr.snap_nearest(src_out - src_in).max(fr.frame_duration());
        let lid = r["layer"].as_u64().map(effectcraft_project::LayerId);
        let end = s.project.comp(cid).and_then(|c| c.layer(lid?)).map_or(at + len, |l| l.out_point);
        s.set_time_of(cid, end);
        return Ok(json!({"layer": r["layer"], "in": at.seconds(), "duration": (end - at).seconds()}));
    }
    let len = fr.snap_nearest(src_out - src_in).max(fr.frame_duration());
    if at >= comp.duration {
        return Err(bad(c, "the current time is past the end of the composition"));
    }
    let it = s.project.item(item).cloned().ok_or_else(|| bad(c, "no such item"))?;
    let (src, size) = match &it.kind {
        ItemKind::Footage(f) => (LayerSource::Footage { item }, (f.width, f.height)),
        ItemKind::Solid(so) => (LayerSource::Solid { item }, (so.width, so.height)),
        _ => return Err(bad(c, "not footage")),
    };
    let label = if ripple { "Ripple Insert Edit" } else { "Overlay Edit" };
    let id = s.edit(label, None, |proj, st| {
        let mut next = proj.next_id;
        let cm = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        if ripple {
            let mut added = vec![];
            for i in 0..cm.layers.len() {
                let l = &mut cm.layers[i];
                if l.in_point >= at {
                    l.start_time += len;
                    l.in_point += len;
                    l.out_point += len;
                } else if l.out_point > at {
                    // Split: the part after the current time moves back.
                    let mut b = l.clone();
                    super::edit::reid(&mut b, &mut next);
                    l.out_point = at;
                    b.in_point = at + len;
                    b.out_point += len;
                    b.start_time += len;
                    added.push((i, b));
                }
            }
            for (i, b) in added.into_iter().rev() {
                cm.layers.insert(i, b);
            }
        }
        proj.next_id = next;
        let mut l = build::layer(proj, &comp, &it.name, src, size, Some(len));
        l.start_time = at - src_in;
        l.in_point = at;
        // Keep the full marked length past the comp's end (After Effects); the comp just doesn't show it.
        l.out_point = at + len;
        let lid = l.id;
        let cm = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        cm.layers.insert(0, l);
        st.selected_layers = vec![lid];
        st.selected_props.clear();
        st.selected_keys.clear();
        Ok(lid)
    })?;
    Ok(json!({"layer": id.0, "in": at.seconds(), "duration": len.seconds()}))
}

/// File ▸ Trim… (`footage.open` without `item`) opens what [`footage_item`] would: the Footage
/// panel's footage, else the first item selected in the Project panel when it is footage.
fn can_open(s: &Session) -> std::result::Result<(), String> {
    if selected_footage(s).is_some() || s.state.footage_panel.is_some() {
        Ok(())
    } else {
        Err("select a video, audio or picture file in the Media panel".into())
    }
}

/// The first item selected in the Project panel when it is footage the Footage panel can show.
fn selected_footage(s: &Session) -> Option<ItemId> {
    let id = *s.state.project_selection.first()?;
    match &s.project.item(id)?.kind {
        ItemKind::Footage(f) if f.kind != effectcraft_project::FootageKind::Data => Some(id),
        ItemKind::Solid(_) => Some(id),
        _ => None,
    }
}

fn has_view_or_footage(s: &Session) -> std::result::Result<(), String> {
    if s.state.footage_panel.is_some() { Ok(()) } else { Err("open footage in the Footage panel first".into()) }
}

fn can_edit(s: &Session) -> std::result::Result<(), String> {
    has_view_or_footage(s)?;
    super::has_comp(s)
}

fn info(s: &mut Session, _: &Value) -> Result<Value> {
    super::footage_marks::sync_view(s);
    let Some(v) = &s.state.footage_panel else { return Ok(Value::Null) };
    let (dur, fr) = source_timing(s, v.item);
    let item = s.project.item(v.item);
    let name = item.map(|i| i.name.clone()).unwrap_or_default();
    let frame = fr.frame_at(v.time);
    let problem = item.and_then(|i| s.footage.item_problem(i));
    Ok(
        json!({"item": v.item.0, "name": name, "time": v.time.seconds(), "frame": frame, "timecode": timecode(item, fr, frame), "in": v.in_point.map(|t| t.seconds()), "out": v.out_point.map(|t| t.seconds()), "duration": dur.map(|d| d.seconds()), "frameRate": fr.as_f64(), "problem": problem}),
    )
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!("footage.open", "Open in Footage Panel", [], None, "{item: id|name}", can_open, open),
        cmd!(
            "clip.matchFrame",
            "Match Frame",
            [],
            None,
            "{comp?, layer? (default: a selected clip under the playhead, else the topmost), time? (s)} → {layer, item, frame, time} — opens the clip's footage in the Footage panel at the frame shown (a nested composition opens itself, at that time)",
            super::has_comp,
            match_frame
        ),
        // The help points at the file probe.
        crate::query!(
            "footage.info",
            "Footage Panel State",
            "{} - the Footage panel's item (null when none is open); a file's codec, size and rate: mediaBrowser.fileInfo {path}",
            info
        ),
        cmd!("footage.setTime", "Footage Panel Time", [], None, "{time? (s, source) | frame?}", has_view_or_footage, set_time),
        // `item?`; saved with the project for footage with a duration.
        cmd!("footage.setIn", "Set In Point", [], None, "{item?, time? | frame? (default: the panel's time)}", can_mark, |s, p| set_mark(s, p, false)),
        cmd!("footage.setOut", "Set Out Point", [], None, "{item?, time? | frame? (default: the panel's time)}", can_mark, |s, p| set_mark(s, p, true)),
        cmd!("footage.clearInOut", "Clear In and Out", [], None, "{item?}", can_mark, clear_marks),
        cmd!("footage.overlayEdit", "Overlay Edit", [], None, "{item?, comp?, in? (s), out? (s), at? (comp s; default the current time)}", can_edit, |s, p| {
            edit_into_comp(s, p, false)
        }),
        cmd!(
            "footage.rippleInsertEdit",
            "Ripple Insert Edit",
            [],
            None,
            "{item?, comp?, in? (s), out? (s), at? (comp s; default the current time)}",
            can_edit,
            |s, p| edit_into_comp(s, p, true)
        ),
    ]
}

/// The time an edit from the Footage panel lands at in a sequence: `at`, except that the last frame
/// of a sequence whose clips end with it (the furthest the playhead goes) means the end of the clips.
fn sequence_insert_time(comp: &effectcraft_project::Comp, at: Tick) -> Tick {
    let fr = comp.frame_rate;
    // A playhead left past the end (undo shortened the sequence) is on its last frame too.
    let last = (comp.duration - comp.frame_duration()).max(Tick::ZERO);
    let at = at.min(last);
    match effectcraft_project::edit_sequence::content_end(comp) {
        Some(end) if at >= last && end >= at => fr.snap_nearest(end),
        _ => at,
    }
}

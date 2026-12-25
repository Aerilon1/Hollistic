//! In / Out marks saved on footage items ([`effectcraft_project::Footage::marks`]).
//!
//! The Footage panel's `footage.setIn` / `setOut` / `clearInOut` write them as undoable project
//! edits (a burst of presses on one item is one undo step), so they are saved with the project,
//! come back when the item is opened again and work without the panel open. Every way of putting
//! the item into a composition or a sequence honours them (`layer.addItem`,
//! `file.newCompFromSelection`, `clip.add`, `sequence.fromFootage`, the panel's Overlay / Ripple
//! Insert Edit): the layer keeps the whole source, only its In / Out (and start) change.
//! `footage.makeSubclip` turns the marked range into an item of its own.
//!
//! Rules:
//! - Marks are source frames at the footage's frame rate, both ends inclusive, so Interpret
//!   Footage ▸ Conform to frame rate keeps the same frames marked.
//! - Only footage with a duration has saved marks (movies, sound, image sequences); stills and
//!   solids keep the panel's session-only marks as before.
//! - With Loop > 1 the marks stay within the first loop (the file's frames once; the layer added
//!   from them is as long as the range, not every loop up to `looped_duration()`).
//! - A file that became shorter (Replace Footage, Reload) clamps the marks when they are used; the
//!   saved frames stay as they were.

use effectcraft_color::Label;
use effectcraft_project::footage_marks::{Marks, SourceRange};
use effectcraft_project::{ItemId, ItemKind, Project};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::footage_panel::FootageView;

// The range maths lives in `effectcraft-sequence-edit`.
use super::{CommandSpec, bad, str_p};
use crate::{EngineError, Result, Session, cmd};
pub(crate) use effectcraft_sequence_edit::footage_marks::{clip_range, marked_duration, trim_layer, view_points};
pub use effectcraft_sequence_edit::footage_marks::{footage_marks_range, label, label_parts, last_frame, marked_frames};
use effectcraft_sequence_edit::footage_marks::{insert_user_marker, marker_frames, marker_subclip_name};
pub use effectcraft_sequence_edit::footage_marks::{is_subclip, open_time, subclip_name};

/// A Footage panel view of `item` built from its saved marks (the panel shows other footage or
/// none), so the edits honour them without the panel open.
pub(crate) fn view_of(project: &Project, item: ItemId) -> Option<FootageView> {
    let (in_point, out_point) = view_points(project, item)?;
    Some(FootageView { item, time: Tick::ZERO, in_point, out_point })
}

/// The Footage panel's In / Out follow the shown item's saved marks (after an edit, undo, redo or
/// opening a project).
pub(crate) fn sync_view(s: &mut Session) {
    let Some(item) = s.state.footage_panel.as_ref().map(|v| v.item) else { return };
    let Some((a, b)) = view_points(&s.project, item) else { return };
    if let Some(v) = s.state.footage_panel.as_mut() {
        v.in_point = a;
        v.out_point = b;
    }
}

/// The panel state `footage.setIn` / `setOut` return: the panel's when it shows `item`, else one
/// built from the item's marks.
fn view_json(s: &Session, item: ItemId) -> Value {
    match s.state.footage_panel.as_ref().filter(|v| v.item == item) {
        Some(v) => json!(v),
        None => json!(view_of(&s.project, item)),
    }
}

fn write_marks(s: &mut Session, item: ItemId, label: &str, m: Option<SourceRange>) -> Result<()> {
    let key = format!("footage-marks-{}", item.0);
    s.edit(label, Some(&key), |proj, _| {
        match proj.item_mut(item).map(|i| &mut i.kind) {
            Some(ItemKind::Footage(f)) => f.marks = Marks(m),
            _ => return Err(EngineError::Other(format!("item {} is not footage", item.0))),
        }
        Ok(())
    })?;
    sync_view(s);
    Ok(())
}

/// `footage.setIn` / `setOut` on footage with saved marks: `Ok(None)` when `item` keeps the
/// panel's session-only marks instead (a still, a solid).
pub(crate) fn set_mark(s: &mut Session, p: &Value, item: ItemId, out: bool, c: &str) -> Result<Option<Value>> {
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { return Ok(None) };
    let Some(last) = last_frame(f) else { return Ok(None) };
    let fr = f.frame_rate;
    let current = marked_frames(f);
    let panel = s.state.footage_panel.as_ref().filter(|v| v.item == item).map(|v| v.time);
    let t = super::footage_panel::source_time(s, p, item)
        .or(panel)
        .ok_or_else(|| bad(c, "pass `time` or `frame` (the Footage panel doesn't show this footage)"))?;
    let frame = fr.frame_at(t).clamp(0, last);
    let (mut a, mut b) = current.unwrap_or((0, last));
    if out {
        b = frame;
        // An Out before the In clears the In.
        if a > b {
            a = 0;
        }
    } else {
        a = frame;
        if b < a {
            b = last;
        }
    }
    // The whole file marked is no marks.
    // A subclip stays one.
    let m = (a > 0 || b < last).then_some(SourceRange { in_frame: a, out_frame: b, subclip: is_subclip(f) });
    write_marks(s, item, if out { "Set Out Point" } else { "Set In Point" }, m)?;
    Ok(Some(view_json(s, item)))
}

/// `footage.clearInOut` on footage with saved marks: `false` when `item` keeps the panel's
/// session-only marks instead.
pub(crate) fn clear(s: &mut Session, item: ItemId) -> Result<bool> {
    let Some(ItemKind::Footage(f)) = s.project.item(item).map(|i| &i.kind) else { return Ok(false) };
    if last_frame(f).is_none() {
        return Ok(false);
    }
    write_marks(s, item, "Clear In and Out", None)?;
    Ok(true)
}

/// The marks commands run on the Footage panel's footage, else the Project panel's selection.
pub(crate) fn can_mark(s: &Session) -> std::result::Result<(), String> {
    let footage = |i: &ItemId| s.project.item(*i).is_some_and(|x| matches!(x.kind, ItemKind::Footage(_) | ItemKind::Solid(_)));
    if s.state.footage_panel.is_some() || s.state.project_selection.iter().any(footage) {
        Ok(())
    } else {
        Err("open footage in the Footage panel or select it in the Project panel".into())
    }
}

/// Make Subclip: a copy of the footage item (its interpretation, AI Processing, duplicate-frame
/// map and proxy included) that keeps the marked range as its own marks, named
/// "name [in–out]" (or `name`), numbered when that name is taken, in the same folder; selected.
fn make_subclip(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "footage.makeSubclip";
    let item = super::footage_panel::footage_item(s, p, CMD)?;
    let it = s.project.item(item).cloned().ok_or_else(|| bad(CMD, "no such item"))?;
    let ItemKind::Footage(f) = &it.kind else { return Err(bad(CMD, "a subclip is made from footage")) };
    if last_frame(f).is_none() {
        return Err(bad(CMD, "a still has no In and Out to make a subclip of"));
    }
    let (a, b) = marked_frames(f).ok_or_else(|| bad(CMD, "set an In or Out point first"))?;
    let base = match str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) => n.to_string(),
        // The comment of a marker logged inside the range.
        None => subclip_name(&s.project, item).unwrap_or_else(|| format!("{} [{}–{}]", it.name, f.timecode(a), f.timecode(b))),
    };
    let (id, name) = s.edit("Make Subclip", None, |proj, st| {
        let (nid, name) = add_subclip(proj, &it, (a, b), &base, it.parent);
        st.project_selection = vec![nid];
        Ok((nid, name))
    })?;
    Ok(json!({"item": id.0, "name": name, "inFrame": a, "outFrame": b}))
}

/// A subclip of `it` (footage) over frames `(a, b)` named `base` (numbered when
/// taken) in `parent`: a copy that keeps the range as its marks. The logged markers stay on the
/// master (the log is where the selects came from), so the copy starts without them.
fn add_subclip(
    proj: &mut effectcraft_project::Project,
    it: &effectcraft_project::Item,
    (a, b): (i64, i64),
    base: &str,
    parent: Option<ItemId>,
) -> (ItemId, String) {
    let mut kind = it.kind.clone();
    if let ItemKind::Footage(nf) = &mut kind {
        nf.marks = Marks(Some(SourceRange { in_frame: a, out_frame: b, subclip: true }));
        nf.user_markers = Default::default();
    }
    let name = proj.unique_item_name(base, |_| false);
    let nid = proj.add_item(&name, it.label, parent, kind);
    if let Some(n) = proj.item_mut(nid) {
        n.proxy = it.proxy.clone();
    }
    (nid, name)
}

/// The footage item `p` names (`item?`, else the Footage panel's, else the selected)
/// with a duration, for the logged-marker commands.
fn log_item(s: &Session, p: &Value, c: &str) -> Result<ItemId> {
    let item = super::footage_panel::footage_item(s, p, c)?;
    match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if last_frame(f).is_some() => Ok(item),
        _ => Err(bad(c, "markers are logged on footage with a duration (a movie, sound or image sequence)")),
    }
}

fn footage_of(s: &Session, item: ItemId) -> Option<&effectcraft_project::Footage> {
    match s.project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) => Some(f),
        _ => None,
    }
}

fn marker_index(s: &Session, p: &Value, item: ItemId, c: &str) -> Result<usize> {
    let n = footage_of(s, item).map_or(0, |f| f.user_markers.0.len());
    match p.get("index").and_then(Value::as_u64) {
        Some(i) if (i as usize) < n => Ok(i as usize),
        Some(i) => Err(bad(c, format!("no marker #{i} ({n} markers)"))),
        None => Err(bad(c, "give the marker `index` (0-based)")),
    }
}

fn marker_json(f: &effectcraft_project::Footage, i: usize, m: &effectcraft_project::Marker) -> Value {
    let r = marker_frames(f, m);
    json!({"index": i, "time": m.time.seconds(), "frame": f.frame_rate.frame_at(m.time), "duration": m.duration.seconds(), "comment": m.comment,
        "inFrame": r.map(|r| r.0), "outFrame": r.map(|r| r.1)})
}

/// `footage.markers`: the footage's logged markers (sorted by time).
fn list_markers(s: &mut Session, p: &Value) -> Result<Value> {
    let item = log_item(s, p, "footage.markers")?;
    let f = footage_of(s, item).ok_or_else(|| bad("footage.markers", "not footage"))?;
    Ok(Value::Array(f.user_markers.0.iter().enumerate().map(|(i, m)| marker_json(f, i, m)).collect()))
}

fn apply_marker_fields(s: &Session, p: &Value, item: ItemId, m: &mut effectcraft_project::Marker, c: &str) -> Result<()> {
    let fr = footage_of(s, item).map(|f| f.frame_rate).ok_or_else(|| bad(c, "not footage"))?;
    if let Some(t) = super::footage_panel::source_time(s, p, item) {
        m.time = t;
    }
    if let Some(d) = super::f_p(p, "duration") {
        m.duration = fr.snap_nearest(Tick::from_seconds_f64(d.max(0.0)));
    }
    if let Some(v) = str_p(p, "comment") {
        m.comment = v.into();
    }
    Ok(())
}

/// `footage.addMarker`: log a marker on the footage at `time` / `frame` (default the Footage
/// panel's time), with an optional `duration` (a range, which Make Subclip from Marker uses) and
/// `comment`.
fn add_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.addMarker";
    let item = log_item(s, p, C)?;
    let panel = s.state.footage_panel.as_ref().filter(|v| v.item == item).map(|v| v.time);
    let mut m = effectcraft_project::Marker { time: panel.unwrap_or(Tick::ZERO), ..Default::default() };
    apply_marker_fields(s, p, item, &mut m, C)?;
    let at = m.time;
    let i = s.edit("Add Footage Marker", None, |proj, _| match proj.item_mut(item).map(|i| &mut i.kind) {
        Some(ItemKind::Footage(f)) => Ok(insert_user_marker(f, m)),
        _ => Err(EngineError::Other(format!("item {} is not footage", item.0))),
    })?;
    Ok(json!({"item": item.0, "index": i, "time": at.seconds()}))
}

/// `footage.setMarker`: change the logged marker `index`'s `time` / `frame`, `duration` or `comment`.
fn set_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.setMarker";
    let item = log_item(s, p, C)?;
    let i = marker_index(s, p, item, C)?;
    let mut m = footage_of(s, item).and_then(|f| f.user_markers.0.get(i).cloned()).ok_or_else(|| bad(C, "no such marker"))?;
    apply_marker_fields(s, p, item, &mut m, C)?;
    let at = s.edit("Edit Footage Marker", None, |proj, _| match proj.item_mut(item).map(|i| &mut i.kind) {
        Some(ItemKind::Footage(f)) => {
            f.user_markers.0.remove(i);
            Ok(insert_user_marker(f, m))
        }
        _ => Err(EngineError::Other(format!("item {} is not footage", item.0))),
    })?;
    Ok(json!({"item": item.0, "index": at}))
}

/// `footage.removeMarker`: delete the logged marker `index`.
fn remove_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.removeMarker";
    let item = log_item(s, p, C)?;
    let i = marker_index(s, p, item, C)?;
    s.edit("Delete Footage Marker", None, |proj, _| {
        if let Some(ItemKind::Footage(f)) = proj.item_mut(item).map(|i| &mut i.kind) {
            f.user_markers.0.remove(i);
        }
        Ok(())
    })?;
    Ok(Value::Null)
}

/// `footage.markerToInOut`: Set In/Out to Marker. `which` `both` (default) sets In at the marker
/// and, for a ranged marker, Out at its end (a point marker sets In only); `in` / `out` set one
/// end at the marker's start / end (a point marker's time).
fn marker_to_in_out(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.markerToInOut";
    let item = log_item(s, p, C)?;
    let i = marker_index(s, p, item, C)?;
    let f = footage_of(s, item).ok_or_else(|| bad(C, "not footage"))?;
    let last = last_frame(f).unwrap_or(0);
    let m = f.user_markers.0.get(i).ok_or_else(|| bad(C, "no such marker"))?;
    let start = f.frame_rate.frame_at(m.time).clamp(0, last);
    let range = marker_frames(f, m);
    let end = range.map_or(start, |r| r.1);
    let (ci, co) = marked_frames(f).unwrap_or((0, last));
    // Review: the end left alone follows Set In / Set Out (`set_mark`): an Out before the new In
    // goes to the last frame, an In after the new Out to the first.
    let keep_out = if co < start { last } else { co };
    let keep_in = if ci > end { 0 } else { ci };
    let (a, b) = match str_p(p, "which").unwrap_or("both") {
        "both" => (start, if range.is_some() { end } else { keep_out }),
        "in" => (start, keep_out),
        "out" => (keep_in, end),
        w => return Err(bad(C, format!("`which` is in, out or both, not {w}"))),
    };
    let sub = is_subclip(f);
    let marks = (a > 0 || b < last).then_some(SourceRange { in_frame: a, out_frame: b, subclip: sub });
    write_marks(s, item, "Set In/Out to Marker", marks)?;
    Ok(json!({"item": item.0, "inFrame": a, "outFrame": b}))
}

/// `footage.makeSubclipFromMarker`: a subclip of a ranged marker's span, named from its note.
fn subclip_from_marker(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.makeSubclipFromMarker";
    let item = log_item(s, p, C)?;
    let i = marker_index(s, p, item, C)?;
    let it = s.project.item(item).cloned().ok_or_else(|| bad(C, "no such item"))?;
    let f = footage_of(s, item).ok_or_else(|| bad(C, "not footage"))?;
    let m = f.user_markers.0.get(i).ok_or_else(|| bad(C, "no such marker"))?;
    let (a, b) = marker_frames(f, m).ok_or_else(|| bad(C, "this marker has no range: give it a duration first"))?;
    let base = match str_p(p, "name").map(str::trim).filter(|n| !n.is_empty()) {
        Some(n) => n.to_string(),
        None => marker_subclip_name(&it.name, f, m).unwrap_or_else(|| it.name.clone()),
    };
    let (id, name) = s.edit("Make Subclip from Marker", None, |proj, st| {
        let (nid, name) = add_subclip(proj, &it, (a, b), &base, it.parent);
        st.project_selection = vec![nid];
        Ok((nid, name))
    })?;
    Ok(json!({"item": id.0, "name": name, "inFrame": a, "outFrame": b}))
}

/// `footage.makeSubclipsFromMarkers`: a subclip of every ranged marker, in time order, into the
/// `bin` folder (default `Selects`, made when missing) — one undo step.
fn subclips_from_markers(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "footage.makeSubclipsFromMarkers";
    let item = log_item(s, p, C)?;
    let it = s.project.item(item).cloned().ok_or_else(|| bad(C, "no such item"))?;
    let f = footage_of(s, item).ok_or_else(|| bad(C, "not footage"))?;
    let ranged: Vec<((i64, i64), String)> =
        f.user_markers.0.iter().filter_map(|m| Some((marker_frames(f, m)?, marker_subclip_name(&it.name, f, m)?))).collect();
    if ranged.is_empty() {
        return Err(bad(C, "no range markers: give a marker a duration first"));
    }
    let bin = str_p(p, "bin").map(str::trim).filter(|n| !n.is_empty()).unwrap_or("Selects").to_string();
    let (folder, made) = s.edit("Make Subclips from Markers", None, |proj, st| {
        let folder = proj.folder_named(&bin).unwrap_or_else(|| proj.add_item(&bin, Label::Yellow, it.parent, ItemKind::Folder));
        let mut made: Vec<(ItemId, String, (i64, i64))> = vec![];
        for (r, name) in &ranged {
            let (id, n) = add_subclip(proj, &it, *r, name, Some(folder));
            made.push((id, n, *r));
        }
        st.project_selection = made.iter().map(|m| m.0).collect();
        Ok((folder, made))
    })?;
    let items: Vec<Value> = made.iter().map(|(id, name, r)| json!({"item": id.0, "name": name, "inFrame": r.0, "outFrame": r.1})).collect();
    Ok(json!({"bin": folder.0, "items": items}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "footage.addMarker",
            "Add Footage Marker",
            [],
            None,
            "{item?, time? (s, source) | frame?, duration? (s), comment?} → {item, index, time}",
            can_mark,
            add_marker
        ),
        cmd!("footage.setMarker", "Edit Footage Marker", [], None, "{item?, index, time? | frame?, duration?, comment?} → {item, index}", can_mark, set_marker),
        cmd!("footage.removeMarker", "Delete Footage Marker", [], None, "{item?, index}", can_mark, remove_marker),
        crate::query!("footage.markers", "Footage Markers", "{item?} → [{index, time, frame, duration, comment, inFrame, outFrame}]", list_markers),
        cmd!(
            "footage.markerToInOut",
            "Set In/Out to Marker",
            [],
            None,
            "{item?, index, which? (both|in|out)} → {item, inFrame, outFrame}",
            can_mark,
            marker_to_in_out
        ),
        cmd!(
            "footage.makeSubclipFromMarker",
            "Make Subclip from Marker",
            [],
            None,
            "{item?, index, name?} → {item, name, inFrame, outFrame}",
            can_mark,
            subclip_from_marker
        ),
        cmd!(
            "footage.makeSubclipsFromMarkers",
            "Make Subclips from All Range Markers",
            [],
            None,
            "{item?, bin? (default Selects)} → {bin, items: [{item, name, inFrame, outFrame}]}",
            can_mark,
            subclips_from_markers
        ),
        cmd!(
            "footage.makeSubclip",
            "Make Subclip",
            [],
            None,
            "{item?: id|name (default: the Footage panel's, else the selected), name? (default: the first line of a marker comment logged inside the In / Out, else `name [in–out]`)} → {item, name, inFrame, outFrame}",
            can_mark,
            make_subclip
        ),
    ]
}

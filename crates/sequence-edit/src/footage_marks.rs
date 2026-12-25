//! The Footage In / Out range maths: the frames a footage item's saved marks cover,
//! the layer and clip ranges they give, and the Project panel's label. Moved out of
//! `engine/src/commands/footage_marks.rs`, which keeps the commands and re-exports these names.
//!
//! Marks are source frames at the footage's frame rate, both ends inclusive; only footage with a
//! duration has saved marks (movies, sound, image sequences).

use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, Layer, Project};
use effectcraft_time::{FrameRate, Tick};

/// The last frame a footage item's marks can reach (its first loop, at its frame rate), or `None`
/// when the item has no saved marks (stills, data, 3D models, nothing probed yet).
pub fn last_frame(f: &Footage) -> Option<i64> {
    if !matches!(f.kind, FootageKind::Video | FootageKind::Audio | FootageKind::Sequence) {
        return None;
    }
    let d = f.play_duration();
    if d <= Tick::ZERO {
        return None;
    }
    let fr = f.frame_rate;
    Some(fr.frame_at((d - fr.frame_duration()).max(Tick::ZERO)).max(0))
}

/// The footage's saved marks as frames, clamped to the file as it is now (`None`: no marks).
pub fn marked_frames(f: &Footage) -> Option<(i64, i64)> {
    let last = last_frame(f)?;
    let m = f.marks.0?;
    let a = m.in_frame.clamp(0, last);
    Some((a, m.out_frame.clamp(a, last)))
}

/// The source range `[in, out)` (source time) that `item`'s saved marks cover; `None` for an item
/// without marks (and anything but footage).
pub fn footage_marks_range(project: &Project, item: ItemId) -> Option<(Tick, Tick)> {
    let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { return None };
    let (last, (a, b)) = (last_frame(f)?, marked_frames(f)?);
    let fr = f.frame_rate;
    // Out is inclusive: the range ends after its frame (at the file's end when that is the last).
    let end = if b >= last { f.play_duration().max(fr.tick_of(a + 1)) } else { fr.tick_of(b + 1) };
    Some((fr.tick_of(a), end))
}

/// How long `item`'s marked range lasts (`None`: no marks).
pub fn marked_duration(project: &Project, item: ItemId) -> Option<Tick> {
    footage_marks_range(project, item).map(|(a, b)| b - a)
}

/// Trim a new layer of `item` (In at its In point) to the item's marks: the layer keeps the whole
/// source and starts the marked range at its In point, as long as the range (snapped to the comp's
/// frames, and past the comp's end when the range is longer, like any footage layer).
pub fn trim_layer(project: &Project, item: ItemId, l: &mut Layer, fr: FrameRate) {
    let Some((a, b)) = footage_marks_range(project, item) else { return };
    let at = l.in_point;
    let (ca, cb) = (l.comp_time(a) - l.start_time, l.comp_time(b) - l.start_time);
    l.start_time = at - ca;
    l.out_point = (at + fr.snap_nearest(cb - ca)).max(at + fr.frame_duration());
}

/// `clip.add`'s source range `[in, out)` of `item` (whose whole source lasts `full`): `in` / `out`
/// (source time) when given, else the item's marks, else all of it.
pub fn clip_range(project: &Project, item: ItemId, in_p: Option<Tick>, out_p: Option<Tick>, full: Tick) -> std::result::Result<(Tick, Tick), String> {
    let marks = footage_marks_range(project, item);
    let snap = |t: Tick| project.item(item).and_then(|i| i.frame_rate()).map_or(t, |r| r.snap_nearest(t));
    let full = full.max(Tick::ZERO);
    let a = in_p.map(snap).or(marks.map(|m| m.0)).unwrap_or(Tick::ZERO).max(Tick::ZERO).min(full);
    let b = out_p.map(snap).or(marks.map(|m| m.1)).unwrap_or(full).max(Tick::ZERO).min(full);
    if b <= a {
        return Err("the Out point must be after the In point".into());
    }
    Ok((a, b))
}

/// The marks as the Project panel shows them: In and Out timecodes (Start Timecode applies) and how
/// many frames they span. `None` without marks.
pub fn label_parts(f: &Footage) -> Option<(String, String, i64)> {
    let (a, b) = marked_frames(f)?;
    Some((f.timecode(a), f.timecode(b), b - a + 1))
}

/// The item is a subclip (made by Make Subclip).
pub fn is_subclip(f: &Footage) -> bool {
    f.marks.0.is_some_and(|m| m.subclip)
}

/// Where the Footage panel starts showing `item`: a subclip at its
/// In point (0:00 of the master lies outside it), anything else at its start.
pub fn open_time(project: &Project, item: ItemId) -> Tick {
    match project.item(item).map(|i| &i.kind) {
        Some(ItemKind::Footage(f)) if is_subclip(f) => marked_frames(f).map_or(Tick::ZERO, |(a, _)| f.frame_rate.tick_of(a)),
        _ => Tick::ZERO,
    }
}

/// The name Make Subclip gives `item`'s marked range: the first
/// line of the comment of the earliest marker logged inside it (the footage's own markers, a layer
/// of it's markers, or a composition's or sequence's markers over such a layer), else
/// `name [in–out]`. `None`: not footage with marks.
pub fn subclip_name(project: &Project, item: ItemId) -> Option<String> {
    use effectcraft_project::LayerSource;
    let it = project.item(item)?;
    let ItemKind::Footage(f) = &it.kind else { return None };
    let (a, b) = marked_frames(f)?;
    let fr = f.frame_rate;
    let mut best: Option<(Tick, String)> = None;
    let mut consider = |t: Tick, comment: &str| {
        let line = comment.lines().next().unwrap_or_default().trim();
        if line.is_empty() || t < Tick::ZERO || !(a..=b).contains(&fr.frame_at(t)) {
            return;
        }
        if best.as_ref().is_none_or(|(bt, _)| t < *bt) {
            best = Some((t, line.to_string()));
        }
    };
    for m in f.markers.iter().chain(&f.user_markers.0) {
        consider(m.time, &m.comment);
    }
    for (_, c) in project.comps() {
        for l in c.layers.iter().filter(|l| matches!(l.source, LayerSource::Footage { item: i } if i == item)) {
            // A footage layer's time is its source time.
            for m in &l.markers {
                consider(m.time, &m.comment);
            }
            for m in c.markers.iter().filter(|m| m.time >= l.in_point && m.time < l.out_point) {
                consider(l.layer_time(m.time), &m.comment);
            }
        }
    }
    Some(match best {
        Some((_, line)) => line,
        None => format!("{} [{}–{}]", it.name, f.timecode(a), f.timecode(b)),
    })
}

/// [`label_parts`] as one line: `✂ 0:00:01:00–0:00:02:00 (25 frames)`.
pub fn label(f: &Footage) -> Option<String> {
    label_parts(f).map(|(a, b, n)| format!("✂ {a}–{b} ({n} frames)"))
}

/// What the Footage panel shows for `item`'s saved marks: In and Out (Out exclusive, the range
/// ends after the Out frame), each `None` at the file's own end. `None` for items without saved
/// marks (stills, solids: the panel keeps its own).
pub fn view_points(project: &Project, item: ItemId) -> Option<(Option<Tick>, Option<Tick>)> {
    let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { return None };
    let last = last_frame(f)?;
    let Some((a, b)) = marked_frames(f) else { return Some((None, None)) };
    let fr = f.frame_rate;
    Some(((a > 0).then(|| fr.tick_of(a)), (b < last).then(|| fr.tick_of(b + 1))))
}

/// What the Footage panel's footage is timed by (`footage.step` / `go`): (frame rate, its last
/// frame (`None` for stills and footage without a duration), Start Timecode in frames); `None`
/// when `item` is not footage.
pub fn footage_timing(project: &Project, item: ItemId) -> Option<(FrameRate, Option<i64>, i64)> {
    let Some(ItemKind::Footage(f)) = project.item(item).map(|i| &i.kind) else { return None };
    let last = (f.kind != FootageKind::Still && f.duration > Tick::ZERO)
        .then(|| f.frame_rate.frame_at((f.duration - f.frame_rate.frame_duration()).max(Tick::ZERO)).max(0));
    Some((f.frame_rate, last, f.start_timecode.unwrap_or(0)))
}

// ---------------------------------------------------------------- 2576 footage markers

/// The frames a logged footage marker spans, clamped to the file: `None` for a point
/// marker (no duration), for footage without saved marks (stills) and for a marker past the end.
pub fn marker_frames(f: &Footage, m: &effectcraft_project::Marker) -> Option<(i64, i64)> {
    let last = last_frame(f)?;
    if m.duration <= Tick::ZERO {
        return None;
    }
    let fr = f.frame_rate;
    let a = fr.frame_at(m.time.max(Tick::ZERO));
    if a > last {
        return None;
    }
    let b = fr.frame_at((m.time + m.duration - fr.frame_duration()).max(Tick::ZERO));
    Some((a, b.clamp(a, last)))
}

/// Insert `m` into the footage's logged markers, keeping them sorted by time (a
/// marker at an equal time goes after the earlier ones); the new marker's index.
pub fn insert_user_marker(f: &mut Footage, m: effectcraft_project::Marker) -> usize {
    let v = &mut f.user_markers.0;
    let at = v.partition_point(|x| x.time <= m.time);
    v.insert(at, m);
    at
}

/// The name a subclip made from marker `m` gets: the first line of its note, else
/// `name [in–out]`.
pub fn marker_subclip_name(item_name: &str, f: &Footage, m: &effectcraft_project::Marker) -> Option<String> {
    let (a, b) = marker_frames(f, m)?;
    let line = m.comment.lines().next().unwrap_or_default().trim();
    Some(if line.is_empty() { format!("{item_name} [{}–{}]", f.timecode(a), f.timecode(b)) } else { line.to_string() })
}

/// Keep the logged markers on their frames after the footage's frame rate changed
/// from `old` (Interpret Footage, Apply Interpretation): each marker's time and duration are
/// frame counts at `old`, so they are re-expressed at the footage's current rate.
pub fn rescale_user_markers(f: &mut Footage, old: FrameRate) {
    let new = f.frame_rate;
    if old == new {
        return;
    }
    for m in &mut f.user_markers.0 {
        m.time = new.tick_of(old.frame_at(m.time.max(Tick::ZERO)));
        if m.duration > Tick::ZERO {
            m.duration = new.tick_of(old.frame_at(m.duration));
        }
    }
}

//! The rows of the lane area and the hit tests on them (split out of `panels/edit_timeline.rs`; a pure move).

use super::*;

// ---------------------------------------------------------------- geometry

/// One horizontal row of the lane area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Row {
    pub(super) kind: BarKind,
    pub(super) lane: u16,
    /// 0 = the track's own row, 1.. = overflow rows.
    pub(super) sub: u16,
    pub(super) y0: f32,
    pub(super) h: f32,
}

/// The rows of every track, top to bottom: FX, video tracks (top track first), audio tracks.
/// `extra` points of free room sit above the video tracks (the divider dragged down).
#[cfg(test)]
pub(super) fn rows(edit: &edit_sequence::EditLayout, lay: &Layout, top: f32, extra: f32) -> (Vec<Row>, f32) {
    let (rows, divider, _) = rows_with(edit, lay, top, extra, &[]);
    (rows, divider)
}

/// [`rows`] with free room (`gaps`: section, lane, height) under some tracks, below
/// their last row: the keyframe lanes of the selected clips. Also returns where each gap starts,
/// in the order given (gaps under the same track stack in that order).
pub(super) fn rows_with(edit: &edit_sequence::EditLayout, lay: &Layout, top: f32, extra: f32, gaps: &[(BarKind, u16, f32)]) -> (Vec<Row>, f32, Vec<f32>) {
    let mut out = vec![];
    let mut gap_y = vec![top; gaps.len()];
    let mut y = top;
    let mut after = |kind: BarKind, lane: u16, y: &mut f32| {
        for (i, (k, l, h)) in gaps.iter().enumerate() {
            if *k == kind && *l == lane {
                if let Some(g) = gap_y.get_mut(i) {
                    *g = *y;
                }
                *y += h.max(0.0);
            }
        }
    };
    for sub in 0..lay.fx_rows {
        out.push(Row { kind: BarKind::Fx, lane: 0, sub, y0: y, h: FX_ROW_H });
        y += FX_ROW_H;
    }
    if lay.fx_rows > 0 {
        after(BarKind::Fx, 0, &mut y);
    }
    y += extra;
    let nv = lay.video_rows.len().max(edit.video_tracks.len());
    for lane in (0..nv).rev() {
        let h = edit.video_tracks.get(lane).map(|t| t.height.px()).unwrap_or(44.0);
        let n = lay.video_rows.get(lane).copied().unwrap_or(1).max(1);
        for sub in 0..n {
            let rh = if sub == 0 { h } else { (h * OVERFLOW_K).round() };
            out.push(Row { kind: BarKind::Video, lane: lane as u16, sub, y0: y, h: rh });
            y += rh;
        }
        after(BarKind::Video, lane as u16, &mut y);
    }
    let divider = y;
    y += DIVIDER_H;
    let na = lay.audio_rows.len().max(edit.audio_tracks.len());
    for lane in 0..na {
        let h = edit.audio_tracks.get(lane).map(|t| t.height.px()).unwrap_or(44.0);
        let n = lay.audio_rows.get(lane).copied().unwrap_or(1).max(1);
        for sub in 0..n {
            let rh = if sub == 0 { h } else { (h * OVERFLOW_K).round() };
            out.push(Row { kind: BarKind::Audio, lane: lane as u16, sub, y0: y, h: rh });
            y += rh;
        }
        after(BarKind::Audio, lane as u16, &mut y);
    }
    (out, divider, gap_y)
}

/// `rows` with the room of each keyframe lane (`gaps`: section, lane, height,
/// as given to [`rows_with`]) added to the last row of its track, so a drop over a lane lands on
/// the track the lane sits under (not on the next track, or a new one under the last).
pub(super) fn with_lane_room(rows: &[Row], gaps: &[(BarKind, u16, f32)]) -> Vec<Row> {
    let mut out = rows.to_vec();
    for (kind, lane, h) in gaps {
        if let Some(r) = out.iter_mut().filter(|r| r.kind == *kind && r.lane == *lane).max_by_key(|r| r.sub) {
            r.h += h.max(0.0);
        }
    }
    out
}

pub(super) fn row_of(rows: &[Row], kind: BarKind, lane: u16, sub: u16) -> Option<&Row> {
    rows.iter().find(|r| r.kind == kind && r.lane == lane && r.sub == sub)
}

pub(super) fn row_at(rows: &[Row], y: f32) -> Option<&Row> {
    rows.iter().find(|r| y >= r.y0 && y < r.y0 + r.h)
}

/// The lane under `y` in the section of `kind` (rows above/below the section clamp to it).
pub(super) fn lane_at(rows: &[Row], kind: BarKind, y: f32) -> Option<u16> {
    let sec: Vec<&Row> = rows.iter().filter(|r| r.kind == kind).collect();
    let first = sec.first()?;
    let last = sec.last()?;
    if y < first.y0 {
        return Some(first.lane);
    }
    if y >= last.y0 + last.h {
        return Some(last.lane);
    }
    // A keyframe lane's room under a track belongs to that track.
    sec.iter().rev().find(|r| y >= r.y0).map(|r| r.lane)
}

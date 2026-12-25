//! Detect Beats' markers: a clip's beat grid
//! ([`effectcraft_effects::beat_grid::Grid`], in its source time) as comp / sequence markers, and
//! which markers a re-run replaces.
//!
//! A marker Detect Beats writes is told apart by its comment: `Bar <n>` on a downbeat (in
//! [`DOWNBEAT_LABEL`]), `Beat <bar>.<beat>` on any other beat (in [`BEAT_LABEL`]). A re-run
//! replaces only those, and only inside the clips it analysed.

use effectcraft_color::Label;
use effectcraft_effects::beat_grid::Grid;
use effectcraft_project::{Comp, Layer, Marker};
use effectcraft_time::Tick;

/// The label of a beat marker.
pub const BEAT_LABEL: Label = Label::Aqua;
/// The label of a downbeat marker.
pub const DOWNBEAT_LABEL: Label = Label::Orange;

/// Which beats get a marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Every {
    /// Every n-th beat, counted from the first downbeat (1 = every beat).
    Beats(u32),
    /// The downbeats (every bar).
    Bar,
}

/// What the markers show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// The beats, all in [`BEAT_LABEL`].
    Beats,
    /// Only the downbeats.
    Downbeats,
    /// The beats, the downbeats among them in [`DOWNBEAT_LABEL`].
    Both,
}

/// The comment of beat `beat` of bar `bar` (`downbeat`: written as a downbeat).
pub fn comment(bar: i64, beat: u32, downbeat: bool) -> String {
    if downbeat { format!("Bar {bar}") } else { format!("Beat {bar}.{beat}") }
}

/// Whether Detect Beats wrote `m`: its comment is `Bar <n>` in [`DOWNBEAT_LABEL`] or
/// `Beat <n>.<m>` in [`BEAT_LABEL`], and nothing else of it is set (no duration, chapter, link,
/// cue point or protection). the comment alone also matched the user's own
/// "Bar 3" / "Beat 1.2" markers (made in Red, the default label), which a re-run then deleted; a
/// beat marker the user recoloured or edited is theirs from then on.
pub fn is_beat_marker(m: &Marker) -> bool {
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let plain = m.duration == Tick::ZERO && m.chapter.is_empty() && m.url.is_empty() && m.frame_target.is_empty() && m.cue_point.is_none() && !m.protected;
    let c = m.comment.as_str();
    if let Some(n) = c.strip_prefix("Bar ") {
        return plain && m.label == DOWNBEAT_LABEL && digits(n);
    }
    plain && m.label == BEAT_LABEL && c.strip_prefix("Beat ").and_then(|r| r.split_once('.')).is_some_and(|(a, b)| digits(a) && digits(b))
}

/// The markers of `grid` (the beats of `layer`'s source) in `comp`: at the comp times the layer
/// plays those source times, snapped to the nearest frame, inside the layer's In..Out, one per
/// frame.
pub fn markers(grid: &Grid, comp: &Comp, layer: &Layer, every: Every, kind: Kind) -> Vec<Marker> {
    let fr = comp.frame_rate;
    let step = i64::from(match (kind, every) {
        (Kind::Downbeats, _) | (_, Every::Bar) => grid.beats_per_bar.max(1),
        (_, Every::Beats(n)) => n.max(1),
    });
    let mut out: Vec<Marker> = vec![];
    for (i, &src) in grid.beats.iter().enumerate() {
        if (i as i64 - grid.phase as i64).rem_euclid(step) != 0 {
            continue;
        }
        let (bar, beat) = grid.bar_beat(i);
        let t = fr.snap_nearest(layer.comp_time(Tick::from_seconds_f64(src)));
        if t < Tick::ZERO || t < layer.in_point || t >= layer.out_point || out.last().is_some_and(|m| m.time >= t) {
            continue;
        }
        let down = beat == 1 && kind != Kind::Beats;
        out.push(Marker { time: t, comment: comment(bar, beat, down), label: if down { DOWNBEAT_LABEL } else { BEAT_LABEL }, ..Default::default() });
    }
    out
}

/// Put `new` into `markers` (sorted by time): with `replace`, Detect Beats' own markers in
/// `[span.0, span.1)` go first; without, a new marker on a frame that already has one of them is
/// skipped. Returns (added, removed).
pub fn put(markers: &mut Vec<Marker>, span: (Tick, Tick), new: Vec<Marker>, replace: bool) -> (usize, usize) {
    let before = markers.len();
    if replace {
        markers.retain(|m| !(is_beat_marker(m) && m.time >= span.0 && m.time < span.1));
    }
    let removed = before - markers.len();
    let mut added = 0;
    for m in new {
        if markers.iter().any(|x| x.time == m.time && is_beat_marker(x)) {
            continue;
        }
        markers.push(m);
        added += 1;
    }
    markers.sort_by_key(|m| m.time);
    (added, removed)
}

/// [`put`] for several clips' markers at once (`(span, new)` each): with `replace`, every span's
/// own markers go first, then all the new ones are added. one clip after
/// the other, a later clip's replace deleted the markers an earlier clip of the same run had just
/// put where the two overlap (a crossfade). Returns (added, removed).
pub fn put_all(markers: &mut Vec<Marker>, clips: Vec<((Tick, Tick), Vec<Marker>)>, replace: bool) -> (usize, usize) {
    let mut removed = 0;
    if replace {
        for (span, _) in &clips {
            removed += put(markers, *span, vec![], true).1;
        }
    }
    let added = clips.into_iter().map(|(span, new)| put(markers, span, new, false).0).sum();
    (added, removed)
}

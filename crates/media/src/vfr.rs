//! Hollistic: variable-frame-rate movies (phone and screen recordings).
//!
//! A movie's frames are normally found by their index at the footage's frame rate: the frame at
//! source time `t` is `floor(t × rate)`, asked for at that frame's start. A variable-frame-rate
//! file doesn't follow one rate (a phone drops to 24 fps in the dark and back to 30, a screen
//! recorder writes a frame only when the screen changes), so that index lands on the wrong
//! frames, and the picture drifts away from the sound (which is always read by its real time).
//!
//! Here such a file is noticed when it is probed ([`note`]: frame start times that stray from
//! one steady rate by more than a quarter of a frame, or more than 1 % of frames lasting half as
//! long again or less than half as long as most), which sets [`Footage::vfr`]. While a VFR item
//! plays at its own rate (not conformed in Clip Properties), [`locate`] finds the frame shown at
//! `t` by the frames' real start times, so the viewer and an export show what a media player
//! would at that moment and the sound stays in step. The start times come from the movie's
//! index (ISO-BMFF: MP4 / MOV / M4V); they are kept per file, read again from the file when a
//! saved project is opened. Other containers (Matroska / WebM) keep the steady-rate lookup.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use effectcraft_project::{Footage, FootageKind};
use effectcraft_time::Tick;

/// The start time of every frame of a movie, in display order, as its index records them.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameTimes {
    /// Sorted, distinct; the first is the video's start in the file's own timing (usually 0).
    starts: Vec<Tick>,
    /// The average frame length (the last frame lasts this long).
    average: Tick,
}

/// Most frames a table keeps (about 2.8 hours at 120 fps): a hostile index can't make it grow
/// without bound. Longer files keep the steady-rate lookup.
const MAX_FRAMES: usize = 1 << 20;

impl FrameTimes {
    /// Frame start times from presentation timestamps `pts` in `1 / timescale` seconds (any
    /// order). `None` for fewer than two distinct frames, a zero timescale or too many frames.
    pub fn from_units(pts: impl IntoIterator<Item = i64>, timescale: u32) -> Option<FrameTimes> {
        if timescale == 0 {
            return None;
        }
        let mut units: Vec<i64> = pts.into_iter().take(MAX_FRAMES + 1).collect();
        if units.len() > MAX_FRAMES {
            return None;
        }
        units.sort_unstable();
        units.dedup();
        let starts: Vec<Tick> = units.iter().map(|&u| Tick::from_units(u, i64::from(timescale))).collect();
        FrameTimes::from_starts(starts)
    }

    /// From frame start times already in ticks (sorted and made distinct here).
    pub fn from_starts(mut starts: Vec<Tick>) -> Option<FrameTimes> {
        starts.sort_unstable();
        starts.dedup();
        let (first, last) = (*starts.first()?, *starts.last()?);
        let gaps = i64::try_from(starts.len().checked_sub(1)?).ok().filter(|&g| g > 0)?;
        let average = Tick(last.0.saturating_sub(first.0) / gaps);
        (average > Tick::ZERO).then_some(FrameTimes { starts, average })
    }

    pub fn len(&self) -> usize {
        self.starts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    /// The index of the frame shown at `t`: the last one starting at or before it (the first
    /// before the video starts, the last after it ends).
    pub fn frame_at(&self, t: Tick) -> usize {
        self.starts.partition_point(|s| *s <= t).saturating_sub(1)
    }

    /// Frame `i`'s start time.
    pub fn start(&self, i: usize) -> Option<Tick> {
        self.starts.get(i).copied()
    }

    /// How long frame `i` is shown (the last one: the average frame length).
    pub fn length(&self, i: usize) -> Tick {
        match (self.starts.get(i), self.starts.get(i.saturating_add(1))) {
            (Some(a), Some(b)) => Tick(b.0.saturating_sub(a.0)),
            _ => self.average,
        }
    }

    /// Whether the frames stray from one steady rate: a start more than a quarter of a frame
    /// away from where the average rate puts it, or more than 1 % of the frames (at least one)
    /// lasting 50 % longer or shorter than the median frame. A steady file whose timestamps are
    /// rounded to a coarse clock (33, 33, 34 ms) is not variable.
    pub fn is_variable(&self) -> bool {
        let (Some(first), true) = (self.starts.first(), self.starts.len() >= 3) else { return false };
        let (first, avg) = (i128::from(first.0), i128::from(self.average.0));
        if avg <= 0 {
            return false;
        }
        let drift = self.starts.iter().enumerate().map(|(k, s)| (i128::from(s.0) - first - k as i128 * avg).abs()).max().unwrap_or(0);
        if drift.saturating_mul(4) > avg {
            return true;
        }
        let mut lengths: Vec<i64> = self.starts.iter().zip(self.starts.iter().skip(1)).map(|(a, b)| b.0.saturating_sub(a.0)).collect();
        lengths.sort_unstable();
        let Some(&median) = lengths.get(lengths.len() / 2) else { return false };
        let off = lengths.iter().filter(|&&d| (i128::from(d) - i128::from(median)).abs().saturating_mul(2) > i128::from(median)).count();
        off > 0 && off.saturating_mul(100) > lengths.len()
    }
}

/// The video track's frame start times in the movie's presentation timing: each sample's
/// presentation time plus the track's edit offset. A video track without an edit list that
/// starts late moves back as the movie reader moves it (filmcraft's `rebase_unedited_video`):
/// by the earliest start among it and the audio tracks, so pictures that start after the sound
/// keep that delay (review: moved to 0 on their own, they played that much early).
pub(crate) fn times_of(file: &craft_media::isobmff::Mp4File) -> Option<FrameTimes> {
    use craft_media::isobmff::{Track, TrackKind};
    // (the movie reader's tracks: samples, a sample description and a timescale)
    let playable = |t: &&Track, kind| t.kind == kind && !t.samples.is_empty() && !t.entries.is_empty() && t.timescale > 0;
    let t = file.tracks.iter().find(|t| playable(t, TrackKind::Video))?;
    let offset = t.edit_offset;
    let mut pts: Vec<i64> = t.samples.iter().map(|s| s.pts.saturating_add(offset)).collect();
    if t.edits.is_empty()
        && let Some(min) = pts.iter().copied().min().filter(|&m| m > 0)
    {
        let video_start = Tick::from_units(min, i64::from(t.timescale));
        // an audio track starts at its offset (a negative one only hides priming before zero)
        let audio = file.tracks.iter().filter(|a| playable(a, TrackKind::Audio)).take(filmcraft_media::MAX_AUDIO_STREAMS);
        let shift = audio.fold(video_start, |m, a| m.min(Tick::from_units(a.edit_offset.max(0), i64::from(a.timescale))));
        let back = if shift == video_start { min } else { to_units_round(shift, t.timescale) };
        if back > 0 {
            pts.iter_mut().for_each(|p| *p = p.saturating_sub(back));
        }
    }
    FrameTimes::from_units(pts, t.timescale)
}

/// `t` in `1 / timescale` s, rounded half up (`t` ≥ 0).
fn to_units_round(t: Tick, timescale: u32) -> i64 {
    let tps = i128::from(effectcraft_time::TICKS_PER_SECOND);
    i64::try_from((i128::from(t.0) * i128::from(timescale) + tps / 2) / tps).unwrap_or(i64::MAX)
}

/// Tables of the variable-rate movies seen, by path (`None`: the file was read and is steady or
/// unreadable, so it isn't read again for every frame).
type Tables = HashMap<String, Option<Arc<FrameTimes>>>;

/// Most files remembered; the map starts over past it.
const MAX_TABLES: usize = 256;

fn tables() -> &'static Mutex<Tables> {
    static T: OnceLock<Mutex<Tables>> = OnceLock::new();
    T.get_or_init(Mutex::default)
}

fn remember(path: &str, table: Option<Arc<FrameTimes>>) {
    let mut t = tables().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if t.len() >= MAX_TABLES && !t.contains_key(path) {
        t.clear();
    }
    t.insert(path.to_string(), table);
}

/// Forget the table of `path`: the file may have been replaced, so it is read again when asked for.
pub(crate) fn forget(path: &str) {
    tables().lock().unwrap_or_else(std::sync::PoisonError::into_inner).remove(path);
}

/// Forget every table.
pub(crate) fn clear() {
    tables().lock().unwrap_or_else(std::sync::PoisonError::into_inner).clear();
}

/// At probe time: whether the movie `path` (its parsed index `header`) has a variable frame
/// rate. Its frame times are kept for [`locate`]; probing again (Reload Footage) replaces them.
pub(crate) fn note(path: &str, header: Option<&craft_media::isobmff::Mp4File>) -> bool {
    let table = header.and_then(times_of).filter(FrameTimes::is_variable).map(Arc::new);
    let vfr = table.is_some();
    remember(path, table);
    vfr
}

/// The frame times of the variable-rate movie `path`: remembered, else read from its index
/// (once: a saved project opened in a new session).
pub fn frame_times(path: &str) -> Option<Arc<FrameTimes>> {
    if let Some(known) = tables().lock().unwrap_or_else(std::sync::PoisonError::into_inner).get(path) {
        return known.clone();
    }
    // A file that isn't there now (offline drive) is asked again next time: remembered as steady,
    // a VFR clip whose file came back played by the frame rate all session.
    let file = std::path::Path::new(path);
    let header = crate::stream::movie_header(file);
    if header.is_none() && !file.is_file() {
        return None;
    }
    let parsed = header.as_deref().and_then(|h| crate::io_count::parse_header(h).ok());
    let table = parsed.as_ref().and_then(times_of).filter(FrameTimes::is_variable).map(Arc::new);
    remember(path, table.clone());
    table
}

/// Whether `footage` is looked up by its frames' real times: a variable-rate movie playing at
/// its own rate (a rate conformed in Clip Properties plays every frame at that rate instead).
pub fn by_real_times(footage: &Footage) -> bool {
    footage.vfr && footage.kind == FootageKind::Video && footage.native_rate.is_none_or(|n| n == footage.frame_rate)
}

/// For a variable-rate movie ([`by_real_times`]): the index of the frame shown at source time
/// `t` (after looping) and the media time to ask the decoder for: a quarter into that frame,
/// which tolerates timestamps rounded either way (as the steady-rate lookup does). `None`: look
/// it up by the frame rate.
pub(crate) fn locate(footage: &Footage, t: Tick) -> Option<(i64, Tick)> {
    if !by_real_times(footage) {
        return None;
    }
    let times = frame_times(&footage.path)?;
    Some(lookup(&times, t, footage.duration, footage.loop_count))
}

/// [`locate`] on a known table: `t` wraps at `duration` while the footage loops.
pub fn lookup(times: &FrameTimes, t: Tick, duration: Tick, loops: u32) -> (i64, Tick) {
    let t = if loops > 1 && duration > Tick::ZERO && t >= duration {
        let total = duration.0.saturating_mul(i64::from(loops));
        if t.0 < total { Tick(t.0.rem_euclid(duration.0)) } else { Tick(duration.0.saturating_sub(1)) }
    } else {
        t
    };
    let i = times.frame_at(t);
    let start = times.start(i).unwrap_or(Tick::ZERO);
    let at = Tick(start.0.saturating_add(times.length(i).0 / 4));
    (i64::try_from(i).unwrap_or(i64::MAX), at)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ms(v: &[i64]) -> FrameTimes {
        FrameTimes::from_units(v.iter().copied(), 1000).unwrap()
    }

    #[test]
    fn steady_files_are_not_variable() {
        let cfr: Vec<i64> = (0..300).map(|k| k * 40).collect();
        assert!(!ms(&cfr).is_variable());
        // 30 fps on a millisecond clock: 33, 33, 34 ms.
        let rounded: Vec<i64> = (0..300).map(|k| k * 1000 / 30).collect();
        assert!(!ms(&rounded).is_variable());
        // 29.97 fps on a 30000 clock, out of order (B-frames).
        let mut ntsc: Vec<i64> = (0..120).map(|k| k * 1001).collect();
        ntsc.swap(3, 4);
        assert!(!FrameTimes::from_units(ntsc, 30_000).unwrap().is_variable());
        assert!(FrameTimes::from_units([5], 1000).is_none(), "one frame has no rate");
        assert!(FrameTimes::from_units([5, 9], 0).is_none());
    }

    #[test]
    fn a_rate_change_or_dropped_frames_are_variable() {
        // 30 fps for a second, then 15 fps.
        let mut v: Vec<i64> = (0..30).map(|k| k * 1000 / 30).collect();
        v.extend((0..15).map(|k| 1000 + k * 1000 / 15));
        assert!(ms(&v).is_variable());
        // Three dropped frames in a 25 fps second.
        let dropped: Vec<i64> = (0..25).filter(|k| ![5, 11, 17].contains(k)).map(|k| k * 40).collect();
        assert!(ms(&dropped).is_variable());
    }

    #[test]
    fn frames_are_found_by_their_real_start_times() {
        // Frames start at 0, 100, 150, 400 and 450 ms.
        let t = ms(&[0, 100, 150, 400, 450]);
        let at = |s: f64| t.frame_at(Tick::from_seconds_f64(s));
        assert_eq!(at(-1.0), 0, "before the start: the first frame");
        assert_eq!(at(0.0), 0);
        assert_eq!(at(0.099), 0);
        assert_eq!(at(0.1), 1);
        assert_eq!(at(0.2), 2);
        assert_eq!(at(0.399), 2);
        assert_eq!(at(0.4), 3);
        assert_eq!(at(9.0), 4, "after the end: the last frame");
        // The decoder is asked a quarter into the frame.
        let (i, mt) = lookup(&t, Tick::from_seconds_f64(0.3), Tick::from_seconds_f64(0.5), 1);
        assert_eq!(i, 2);
        assert!((mt.seconds() - 0.2125).abs() < 1e-6, "{}", mt.seconds());
        // Looping wraps at the duration.
        let (i, _) = lookup(&t, Tick::from_seconds_f64(0.6), Tick::from_seconds_f64(0.5), 2);
        assert_eq!(i, 1);
        let (i, _) = lookup(&t, Tick::from_seconds_f64(5.0), Tick::from_seconds_f64(0.5), 2);
        assert_eq!(i, 4, "past every loop: the last frame");
    }

    #[test]
    fn hostile_tables_do_not_overflow() {
        let t = FrameTimes::from_units([i64::MIN, 0, i64::MAX], 1).unwrap();
        let _ = t.is_variable();
        let _ = lookup(&t, Tick(i64::MAX), Tick(i64::MAX), u32::MAX);
        let _ = lookup(&t, Tick(i64::MIN), Tick(1), u32::MAX);
        assert!(FrameTimes::from_units([7, 7, 7], 1000).is_none(), "one distinct frame");
    }
}

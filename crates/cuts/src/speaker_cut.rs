//! Cut to Active Speaker: who talks when, and the shot list that follows them.
//!
//! - [`dominant`]: speech activity per voice from comp-time level envelopes (the silence
//!   envelope's 10 ms windows, [`crate::cuts::with_envelope`]): a voice talks where it is above the
//!   threshold and within a margin of the loudest voice, so one speaker's bleed into the other
//!   microphone doesn't count as talking.
//! - [`bridge`]: activity from word spans (Find Speakers' ids) or windows, short pauses closed.
//! - [`plan`]: the shot list: a picture per turn, short replies held through, an optional wide
//!   picture for crosstalk and long silences, no shot under the minimum length. Pure and
//!   deterministic: the same activity gives the same shots.
//!
//! Times are comp seconds; the engine snaps the cuts to frames (`edit.cutToSpeaker`).

use effectcraft_captions::silence::{Envelope, FLOOR_DB, HOP};
use effectcraft_project::captions::{CaptionTrack, SourceKey};
use effectcraft_project::{Comp, LayerSource};
use effectcraft_time::Tick;

use crate::cuts::{Source, with_envelope};

/// Pauses shorter than this (seconds) inside one voice's speech don't end its turn.
pub const BRIDGE: f64 = 0.5;
/// Speech shorter than this (seconds) is a click or a breath, not a turn.
pub const MIN_SPEECH: f64 = 0.12;
/// Level smoothing before the comparison (windows either side of the centre: 50 ms in all).
const SMOOTH_HALF: usize = 2;

/// Who a shot shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    /// The picture of voice `n` (the order the pictures were given).
    Speaker(usize),
    /// The wide picture (crosstalk, a long silence).
    Wide,
}

/// One shot of the plan: `[start, end)` comp seconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub start: f64,
    pub end: f64,
    pub pick: Pick,
}

/// The planner's lengths (seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShotOpts {
    /// No shot is shorter than this (one is merged into the shot before it, the first into the next).
    pub min_shot: f64,
    /// A reply (or crosstalk) shorter than this keeps the current picture.
    pub hold_short: f64,
    /// A wide picture is given: crosstalk of at least `hold_short` and silences of at least
    /// `wide_silence` go to it.
    pub wide: bool,
    pub wide_silence: f64,
}

impl Default for ShotOpts {
    fn default() -> Self {
        ShotOpts { min_shot: 1.5, hold_short: 1.0, wide: false, wide_silence: 3.0 }
    }
}

/// Close the pauses shorter than `gap` between `spans` (sorted or not) and drop what is left
/// shorter than `min`: one voice's turns.
pub fn bridge(mut spans: Vec<(f64, f64)>, gap: f64, min: f64) -> Vec<(f64, f64)> {
    spans.retain(|s| s.0.is_finite() && s.1.is_finite() && s.1 > s.0);
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f64, f64)> = vec![];
    for (a, b) in spans {
        match out.last_mut() {
            Some(l) if a - l.1 < gap => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out.retain(|s| s.1 - s.0 >= min);
    out
}

/// Smoothed (power average, [`SMOOTH_HALF`] windows each side) levels of one voice.
fn smooth(db: &[f32]) -> Vec<f32> {
    // Each window's power once (it was five `powf` per window: most of a
    // long sequence's preview time, which the dialog runs on every setting change).
    let pw: Vec<f64> = db.iter().map(|v| 10f64.powf(f64::from(v.max(FLOOR_DB)) / 10.0)).collect();
    (0..db.len())
        .map(|i| {
            let lo = i.saturating_sub(SMOOTH_HALF);
            let hi = (i + SMOOTH_HALF + 1).min(db.len());
            let w = pw.get(lo..hi).unwrap_or_default();
            let p: f64 = w.iter().sum::<f64>() / w.len().max(1) as f64;
            if p <= 1e-12 { FLOOR_DB } else { ((10.0 * p.log10()) as f32).max(FLOOR_DB) }
        })
        .collect()
}

/// Each voice's speech (comp seconds) from its levels (dBFS per [`HOP`] window from comp second
/// `t0`; `NaN`: not measured, silence): above `threshold_db` and at most `margin_db` under the
/// loudest voice in that window, pauses under [`BRIDGE`] closed.
pub fn dominant(levels: &[Vec<f32>], t0: f64, threshold_db: f32, margin_db: f32) -> Vec<Vec<(f64, f64)>> {
    let lv: Vec<Vec<f32>> = levels.iter().map(|v| smooth(v)).collect();
    let n = lv.iter().map(Vec::len).max().unwrap_or(0);
    let at = |v: &Vec<f32>, k: usize| v.get(k).copied().filter(|x| !x.is_nan()).unwrap_or(FLOOR_DB);
    let loudest: Vec<f32> = (0..n).map(|k| lv.iter().map(|v| at(v, k)).fold(FLOOR_DB, f32::max)).collect();
    lv.iter()
        .map(|v| {
            let mut spans = vec![];
            let mut run: Option<usize> = None;
            for k in 0..=n {
                let on = k < n && at(v, k) >= threshold_db && at(v, k) >= loudest.get(k).copied().unwrap_or(FLOOR_DB) - margin_db.max(0.0);
                match (on, run) {
                    (true, None) => run = Some(k),
                    (false, Some(r)) => {
                        spans.push((t0 + r as f64 * HOP, t0 + k as f64 * HOP));
                        run = None;
                    }
                    _ => {}
                }
            }
            bridge(spans, BRIDGE, MIN_SPEECH)
        })
        .collect()
}

/// The comp-time levels of one voice (its clips' own sound, `srcs`) over `[a, b)` comp seconds:
/// a [`HOP`] window each, the loudest of its clips playing there, `NaN` where none plays or the
/// envelope isn't measured.
pub fn voice_levels(comp: &Comp, srcs: &[Source], a: f64, b: f64) -> Vec<f32> {
    let n = ((b - a) / HOP).ceil().max(0.0) as usize;
    let mut out = vec![f32::NAN; n];
    for s in srcs {
        let Some(l) = comp.layer(s.layer) else { continue };
        let (i0, i1) = (l.in_point.seconds(), l.out_point.seconds());
        // Only the windows the clip plays in (every clip walked the whole
        // span, holding the envelope lock: a voice cut into many clips made the preview slow).
        let k0 = ((i0.max(a) - a) / HOP - 1.0).floor().max(0.0) as usize;
        let k1 = (((i1.min(b) - a) / HOP).ceil() + 1.0).max(0.0) as usize;
        with_envelope(s, |e| {
            let Some(e) = e else { return };
            for (k, slot) in out.iter_mut().enumerate().take(k1).skip(k0) {
                let t = a + (k as f64 + 0.5) * HOP;
                if t < i0 || t >= i1 {
                    continue;
                }
                let media = l.layer_time(Tick::from_seconds_f64(t)).seconds();
                if media < s.span.0 || media >= s.span.1 {
                    continue;
                }
                if let Some(v) = e.db.get(Envelope::index(media)).copied().filter(|v| !v.is_nan()) {
                    *slot = if slot.is_nan() { v } else { slot.max(v) };
                }
            }
        });
    }
    out
}

/// Speaker `id`'s speech on caption track `track` (Find Speakers' ids), in comp seconds: the words
/// it says in the comp's clips (each word where a clip plays it) and in the comp's mix
/// transcript, pauses under [`BRIDGE`] closed.
pub fn speaker_activity(comp: &Comp, track: &CaptionTrack, id: u32) -> Vec<(f64, f64)> {
    let mut spans: Vec<(f64, f64)> = vec![];
    for ids in &track.speaker_ids {
        let words = ids.words.iter().filter(|w| w.2 == id);
        match ids.source {
            SourceKey::Mix => spans.extend(words.map(|w| (w.0.seconds(), w.1.seconds()))),
            SourceKey::Footage { item, track: audio } => {
                let words: Vec<(Tick, Tick)> = words.map(|w| (w.0, w.1)).collect();
                let clips = comp.layers.iter().filter(|l| {
                    matches!(l.source, LayerSource::Footage { item: i } if i == item)
                        && l.switches.audio
                        && l.stretch > 0.0
                        && effectcraft_project::audio_tracks::layer_track(l) == audio
                });
                for l in clips {
                    for (w0, w1) in &words {
                        let (a, b) = (l.comp_time(*w0).max(l.in_point), l.comp_time(*w1).min(l.out_point));
                        if b > a {
                            spans.push((a.seconds(), b.seconds()));
                        }
                    }
                }
            }
        }
    }
    bridge(spans, BRIDGE, 0.0)
}

/// What one stretch of the comp holds.
#[derive(Clone, Debug, PartialEq)]
enum Label {
    Silence,
    One(usize),
    /// Two or more voices at once (their indices, ascending).
    Many(Vec<usize>),
}

/// The stretches of `[a, b)` with the same voices talking, in order.
fn stretches(activity: &[Vec<(f64, f64)>], a: f64, b: f64) -> Vec<(f64, f64, Label)> {
    let mut edges: Vec<f64> = vec![a, b];
    for v in activity {
        for &(s, e) in v {
            for t in [s, e] {
                if t > a && t < b {
                    edges.push(t);
                }
            }
        }
    }
    edges.sort_by(f64::total_cmp);
    edges.dedup_by(|x, y| (*x - *y).abs() < 1e-9);
    // One sweep (each voice's spans by start, a cursor each) instead of
    // every span tested at every edge.
    let sorted: Vec<Vec<(f64, f64)>> = activity
        .iter()
        .map(|v| {
            let mut v = v.clone();
            v.sort_by(|x, y| x.0.total_cmp(&y.0));
            v
        })
        .collect();
    let mut at = vec![0usize; sorted.len()];
    let mut out: Vec<(f64, f64, Label)> = vec![];
    for w in edges.windows(2) {
        let &[s, e] = w else { continue };
        let mid = (s + e) / 2.0;
        let mut on: Vec<usize> = vec![];
        for (i, (v, j)) in sorted.iter().zip(at.iter_mut()).enumerate() {
            // Spans ending by `mid` never hold a later midpoint either; the first left over
            // holds `mid` when it has started (any later one starts no earlier).
            while v.get(*j).is_some_and(|r| r.1 <= mid) {
                *j += 1;
            }
            if v.get(*j).is_some_and(|r| r.0 <= mid) {
                on.push(i);
            }
        }
        let label = match on.as_slice() {
            [] => Label::Silence,
            [i] => Label::One(*i),
            _ => Label::Many(on),
        };
        match out.last_mut() {
            Some(l) if l.2 == label => l.1 = e,
            _ => out.push((s, e, label)),
        }
    }
    out
}

/// Merge neighbouring shots with the same picture.
fn merge_same(shots: &mut Vec<Shot>) {
    let mut out: Vec<Shot> = Vec::with_capacity(shots.len());
    for s in shots.drain(..) {
        match out.last_mut() {
            Some(l) if l.pick == s.pick => l.end = s.end,
            _ => out.push(s),
        }
    }
    *shots = out;
}

/// The shots of `[a, b)` (comp seconds) for voices talking in `activity` (one list of spans per
/// picture). Each turn gets its speaker's picture, cut at its first word; a turn (or crosstalk)
/// shorter than `hold_short` keeps the current picture; silences keep it too (a long one goes to
/// the wide picture when there is one); the opening silence takes the first shot's picture; a
/// shot under `min_shot` joins the shot before it (the first one: the next). With nobody
/// talking at all the whole span is one shot (the wide picture, else the first).
pub fn plan(activity: &[Vec<(f64, f64)>], a: f64, b: f64, o: &ShotOpts) -> Vec<Shot> {
    if b.partial_cmp(&a) != Some(std::cmp::Ordering::Greater) {
        return vec![];
    }
    let mut cur: Option<Pick> = None;
    let mut picked: Vec<(f64, f64, Option<Pick>)> = vec![];
    for (s, e, label) in stretches(activity, a, b) {
        let long = e - s >= o.hold_short;
        cur = match label {
            Label::One(i) if cur.is_none() || long => Some(Pick::Speaker(i)),
            Label::Many(_) if o.wide && long => Some(Pick::Wide),
            Label::Many(on) => match cur {
                None => on.first().map(|i| Pick::Speaker(*i)),
                held => held,
            },
            Label::Silence if o.wide && e - s >= o.wide_silence => Some(Pick::Wide),
            _ => cur,
        };
        picked.push((s, e, cur));
    }
    let first = picked.iter().find_map(|p| p.2).unwrap_or(if o.wide { Pick::Wide } else { Pick::Speaker(0) });
    let mut shots: Vec<Shot> = picked.into_iter().map(|(start, end, p)| Shot { start, end, pick: p.unwrap_or(first) }).collect();
    merge_same(&mut shots);
    // The shortest-first rule would move cuts around; the first short shot in order goes, so the
    // result reads left to right like an editor would cut it.
    while shots.len() > 1 {
        let Some(k) = shots.iter().position(|s| s.end - s.start < o.min_shot - 1e-9) else { break };
        if k == 0 {
            let s0 = shots.remove(0);
            if let Some(n) = shots.first_mut() {
                n.start = s0.start;
            }
        } else {
            let s = shots.remove(k);
            if let Some(p) = shots.get_mut(k - 1) {
                p.end = s.end;
            }
        }
        merge_same(&mut shots);
    }
    shots
}

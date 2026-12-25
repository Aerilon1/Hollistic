//! Word times from Whisper's own timing (no "Exact word timing" add-on), moved onto the
//! speech the audio's level envelope shows.
//!
//! Whisper's timing runs dynamic time warping through the decoder's cross-attention: it gives one
//! boundary per pair of neighbouring words, so a word ends exactly where the next one starts and
//! the boundary sits where the earlier word's sound stops. A word after a pause therefore starts in
//! the pause (measured on English and Mandarin against the aligner: starts 0.07-0.08 s early in
//! the median, 0.1-0.25 s at caption starts, while ends are within 0.03 s); inside continuous
//! speech its boundaries also come ~0.05 s early, so every time first moves [`SnapOpts::lag`]
//! later (where the envelope shows speech). Then every word start
//! that lies in a quiet stretch moves to where the speech comes back (never earlier than that,
//! and never further than its own word), a start just past an onset moves back to it, and a word
//! end left hanging in a pause (or cut while the sound goes on) moves to where the speech stops.
//!
//! "Speech" is a level within reach of the loud parts around the word: the threshold is set from
//! the 10th and 95th percentiles of the envelope in a few seconds around it. Where those are close
//! together (music or noise under the voice, or a steady sound) nothing moves.
//! Words stay time-ordered, never overlap and keep [`crate::clean::MIN_WORD`].

use effectcraft_project::captions::Word;
use effectcraft_time::Tick;

use crate::clean::MIN_WORD;
use crate::silence::{Envelope, HOP};

/// How [`snap_words`] reads the envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct SnapOpts {
    /// Every time moves this much later first (seconds): Whisper's boundaries come early even
    /// inside continuous speech (0.05-0.07 s in the median against the aligner on English and
    /// Mandarin with `large-v3-turbo`) and its ends ~0.02 s early.
    pub lag: f64,
    /// Envelope looked at each side of a word for its floor and peak (seconds).
    pub context: f64,
    /// The least spread between the floor and the peak (dB) for the level to be trusted.
    pub min_contrast: f32,
    /// Speech is louder than the peak minus this (dB)…
    pub below_peak: f32,
    /// …and than the floor plus this share of the spread.
    pub above_floor: f32,
    /// A quiet run this long (seconds) is a pause.
    pub min_pause: f64,
    /// A loud run this long (seconds) is speech coming back.
    pub min_voice: f64,
    /// How far a start moves later at most (seconds; also never past its word).
    pub later: f64,
    /// How far a start moves earlier at most (seconds).
    pub earlier: f64,
    /// Sound at a start that belongs to the word before: at most this long (seconds).
    pub lead: f64,
    /// How far an end moves later at most (seconds).
    pub end_later: f64,
}

impl Default for SnapOpts {
    fn default() -> Self {
        SnapOpts {
            lag: 0.04,
            context: 1.5,
            min_contrast: 10.0,
            below_peak: 20.0,
            above_floor: 0.5,
            min_pause: 0.05,
            min_voice: 0.04,
            later: 0.8,
            earlier: 0.12,
            lead: 0.1,
            end_later: 0.25,
        }
    }
}

/// Frames as a count, at least one.
fn frames(secs: f64) -> usize {
    ((secs / HOP).round() as usize).max(1)
}

/// The speech threshold around `[a, b]` seconds, or `None` when the envelope there isn't
/// analysed or doesn't tell speech from the rest.
fn threshold(env: &Envelope, a: f64, b: f64, o: &SnapOpts) -> Option<f32> {
    let (i0, i1) = (Envelope::index(a - o.context), Envelope::index(b + o.context));
    let mut v: Vec<f32> = env.db.get(i0..i1.min(env.db.len()))?.iter().copied().filter(|d| d.is_finite()).collect();
    if v.len() < frames(1.0) {
        return None;
    }
    v.sort_by(f32::total_cmp);
    let at = |q: f64| v.get(((v.len() - 1) as f64 * q) as usize).copied();
    let (floor, peak) = (at(0.10)?, at(0.95)?);
    let spread = peak - floor;
    (spread >= o.min_contrast).then(|| (peak - o.below_peak).max(floor + o.above_floor * spread))
}

/// Whether window `i` is speech: `None` when it isn't analysed.
fn loud(env: &Envelope, i: usize, thr: f32) -> Option<bool> {
    env.db.get(i).copied().filter(|d| d.is_finite()).map(|d| d > thr)
}

/// Whether windows `i..i + n` are all speech (`want`) or all quiet (`!want`).
fn run(env: &Envelope, i: usize, n: usize, thr: f32, want: bool) -> bool {
    (i..i + n).all(|k| loud(env, k, thr) == Some(want))
}

/// The first window in `from..to` where speech comes back (a loud run of `nv` windows).
fn onset(env: &Envelope, from: usize, to: usize, thr: f32, nv: usize) -> Option<usize> {
    (from..to).find(|&j| run(env, j, nv, thr, true))
}

/// Where word `w`'s start belongs (seconds), `None` to keep it. `prev_end`: the earlier word's
/// end (a start never moves before it).
fn start_of(env: &Envelope, s: f64, e: f64, prev_end: f64, thr: f32, o: &SnapOpts) -> Option<f64> {
    let (np, nv) = (frames(o.min_pause), frames(o.min_voice));
    let i_s = Envelope::index(s);
    // The latest a start may go: inside its word, at most `later` on.
    let limit = Envelope::index((e - MIN_WORD).min(s + o.later));
    if limit <= i_s {
        return None;
    }
    let here = loud(env, i_s, thr)?;
    if !here {
        // In a quiet stretch: the word starts where the speech comes back.
        return onset(env, i_s, limit, thr, nv).map(|j| j as f64 * HOP).filter(|t| *t > s);
    }
    // Sound at the start: a short bit of it may be the earlier word's tail, then a pause, then
    // this word.
    let lead_end = (i_s..i_s + frames(o.lead) + 1).find(|&k| loud(env, k, thr) != Some(true));
    if let Some(q) = lead_end
        && q < limit
        && run(env, q, np, thr, false)
    {
        return onset(env, q + np, limit, thr, nv).map(|j| j as f64 * HOP);
    }
    // Speech already going: the start may be just after its onset (a quiet run right before).
    let back = frames(o.earlier);
    let mut k = i_s;
    for _ in 0..back {
        let p = k.checked_sub(1)?;
        if loud(env, p, thr)? {
            k = p;
            continue;
        }
        let t = k as f64 * HOP;
        let quiet_before = k.checked_sub(np).is_some_and(|q| run(env, q, np, thr, false));
        return (quiet_before && t >= prev_end && t < s).then_some(t);
    }
    None
}

/// Where a word's end belongs (seconds), `None` to keep it. `next_start`: the next word's start
/// (an end never moves past it); `s`: the word's (new) start.
fn end_of(env: &Envelope, s: f64, e: f64, next_start: f64, thr: f32, o: &SnapOpts) -> Option<f64> {
    let np = frames(o.min_pause);
    let i_e = Envelope::index(e).checked_sub(1)?;
    let first = Envelope::index(s + MIN_WORD);
    if loud(env, i_e, thr)? {
        // The sound goes on past the end: to where it stops, when a pause follows soon.
        let to = Envelope::index((e + o.end_later).min(next_start));
        let stop = (i_e + 1..to).find(|&k| loud(env, k, thr) != Some(true))?;
        return run(env, stop, np, thr, false).then_some(stop as f64 * HOP).filter(|t| *t > e);
    }
    // A quiet end: back to the word's last sound when a real pause follows it.
    let mut k = i_e;
    while k > first {
        k -= 1;
        if loud(env, k, thr)? {
            let t = (k + 1) as f64 * HOP;
            return run(env, k + 1, np, thr, false).then_some(t).filter(|t| *t < e);
        }
    }
    None
}

/// Move the starts and ends of time-ordered, non-overlapping `words` (media seconds, `env` the
/// same audio's envelope) onto the speech; see the module. Returns how many times moved.
pub fn snap_words(words: &mut [Word], env: &Envelope, o: &SnapOpts) -> usize {
    let mut moved = 0;
    let min = MIN_WORD;
    if o.lag.is_finite() && o.lag != 0.0 {
        let lag = Tick::from_seconds_f64(o.lag);
        // Only where the envelope shows speech (as everything here): synthetic or silent audio
        // and steady beds keep Whisper's times as they are.
        for w in words.iter_mut().filter(|w| threshold(env, w.start.seconds(), w.end.seconds(), o).is_some()) {
            w.start = (w.start + lag).max(Tick::ZERO);
            w.end = (w.end + lag).max(w.start + Tick(1));
        }
    }
    for k in 0..words.len() {
        let prev_end = k.checked_sub(1).and_then(|p| words.get(p)).map_or(0.0, |p| p.end.seconds());
        let Some(w) = words.get_mut(k) else { continue };
        let (s, e) = (w.start.seconds(), w.end.seconds());
        let Some(thr) = threshold(env, s, e, o) else { continue };
        if let Some(t) = start_of(env, s, e, prev_end, thr, o)
            && t + min <= e
            && t >= prev_end
            && (t - s).abs() >= HOP / 2.0
        {
            w.start = Tick::from_seconds_f64(t);
            moved += 1;
        }
    }
    for k in 0..words.len() {
        let next_start = words.get(k + 1).map_or(f64::INFINITY, |n| n.start.seconds());
        let Some(w) = words.get_mut(k) else { continue };
        let (s, e) = (w.start.seconds(), w.end.seconds());
        let Some(thr) = threshold(env, s, e, o) else { continue };
        if let Some(t) = end_of(env, s, e, next_start, thr, o)
            && t >= s + min
            && t <= next_start
            && (t - e).abs() >= HOP / 2.0
        {
            w.end = Tick::from_seconds_f64(t);
            moved += 1;
        }
    }
    // Ordered and apart whatever happened above (rounding to ticks included).
    for k in 1..words.len() {
        let next = words.get(k).map(|w| w.start);
        if let (Some(next), Some(prev)) = (next, words.get_mut(k - 1))
            && prev.end > next
        {
            prev.end = next.max(prev.start + Tick(1));
        }
    }
    moved
}

#[cfg(test)]
#[path = "snap_tests.rs"]
mod tests;

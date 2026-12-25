//! The lines a dub speaks and where they go.
//!
//! Times are seconds on the sequence's timeline. Every input is treated as hostile: lines with
//! no words, times that aren't numbers, lines that end before they start or overlap the next
//! one are cleaned up or skipped, never a panic.

use crate::{MAX_DELAY, MAX_SPEEDUP};

/// One line to speak.
#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

impl Line {
    pub fn new(start: f64, end: f64, text: impl Into<String>) -> Line {
        Line { start, end, text: text.into() }
    }
}

/// The most lines a dub speaks.
pub const MAX_LINES: usize = 20_000;
/// The longest line kept (characters); a longer one is cut at a word.
pub const MAX_LINE_CHARS: usize = 1_000;
/// Times past this (seconds) are not believed.
const MAX_TIME: f64 = 1.0e6;
/// Caption pages closer than this (seconds) are joined into one sentence.
pub const JOIN_GAP: f64 = 0.6;
/// A joined sentence is at most this long (seconds).
pub const JOIN_MAX: f64 = 12.0;
/// The room the last line has after its own end (seconds).
pub const TAIL: f64 = 1.0;
/// The least room a line has.
pub const MIN_ROOM: f64 = 0.3;
/// Silence kept between two lines when one has to wait for the other.
pub const GAP: f64 = 0.08;

/// Whether `t` has anything to say.
pub fn speakable(t: &str) -> bool {
    t.chars().any(char::is_alphanumeric)
}

/// `t` on one line, spaces collapsed, at most [`MAX_LINE_CHARS`] characters (cut at a word).
fn tidy(t: &str) -> String {
    let one: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() <= MAX_LINE_CHARS {
        return one;
    }
    let cut: String = one.chars().take(MAX_LINE_CHARS).collect();
    match cut.rfind(' ') {
        Some(i) if i > 0 => cut.get(..i).unwrap_or(&cut).to_string(),
        _ => cut,
    }
}

/// The lines worth speaking, in time order: text tidied, times made sane (an end before its
/// start becomes the start), lines without words or with times that aren't numbers dropped, at
/// most [`MAX_LINES`].
pub fn clean(lines: Vec<Line>) -> Vec<Line> {
    let mut out: Vec<Line> = lines
        .into_iter()
        .filter(|l| l.start.is_finite() && l.end.is_finite())
        .filter_map(|l| {
            let text = tidy(&l.text);
            if !speakable(&text) {
                return None;
            }
            let start = l.start.clamp(0.0, MAX_TIME);
            let end = l.end.clamp(start, MAX_TIME);
            Some(Line { start, end, text })
        })
        .collect();
    out.sort_by(|a, b| a.start.total_cmp(&b.start).then(a.end.total_cmp(&b.end)));
    out.truncate(MAX_LINES);
    out
}

/// Does `t` end a sentence?
fn ends_sentence(t: &str) -> bool {
    t.trim_end_matches(['"', '\'', ')', '\u{201d}', '\u{2019}']).ends_with(['.', '!', '?', '\u{2026}', '\u{3002}', '\u{ff01}', '\u{ff1f}'])
}

/// Caption pages joined into sentences: a page that doesn't end a sentence is joined with the
/// next one when that starts within `max_gap` seconds and the two together last at most
/// `max_len` seconds. A spoken sentence sounds better than a page cut where the screen was full.
/// `lines` should be [`clean`]ed.
pub fn sentences(lines: &[Line], max_gap: f64, max_len: f64) -> Vec<Line> {
    let mut out: Vec<Line> = vec![];
    for l in lines {
        if let Some(cur) = out.last_mut()
            && !ends_sentence(&cur.text)
            && l.start - cur.end <= max_gap
            && l.start >= cur.start
            && l.end.max(cur.end) - cur.start <= max_len
            && cur.text.len().saturating_add(l.text.len()) < MAX_LINE_CHARS
        {
            cur.text.push(' ');
            cur.text.push_str(&l.text);
            cur.end = cur.end.max(l.end);
            continue;
        }
        out.push(l.clone());
    }
    out
}

/// The time line `i` has before the next line starts: the last line its own length and
/// [`TAIL`]; at least [`MIN_ROOM`]. Lines must be in time order.
pub fn room(lines: &[Line], i: usize) -> f64 {
    let Some(l) = lines.get(i) else { return MIN_ROOM };
    let r = match lines.get(i + 1) {
        Some(n) => n.start - l.start,
        None => l.end - l.start + TAIL,
    };
    if r.is_finite() { r.max(MIN_ROOM) } else { MIN_ROOM }
}

/// How much to speed up a line `len` seconds long that has `room` seconds: 1 when it fits, at
/// most [`MAX_SPEEDUP`] (a longer line then overlaps the next one a little; words are never cut).
pub fn speedup(len: f64, room: f64) -> f64 {
    if !(len.is_finite() && len > 0.0) {
        return 1.0;
    }
    if !(room.is_finite() && room > 0.0) {
        return MAX_SPEEDUP;
    }
    (len / room).clamp(1.0, MAX_SPEEDUP)
}

/// Where each line starts, given how long each one finally is (`lens`, seconds, one per line):
/// at its own start, or just after the line before when that one runs over, but never more than
/// [`MAX_DELAY`] after its own start. So no line ever drifts further than that, however many
/// lines ran long before it.
pub fn place(lines: &[Line], lens: &[f64]) -> Vec<f64> {
    let mut prev_end = f64::NEG_INFINITY;
    let mut out = Vec::with_capacity(lines.len());
    for (i, l) in lines.iter().enumerate() {
        let len = lens.get(i).copied().filter(|x| x.is_finite() && *x > 0.0).unwrap_or(0.0);
        let mut at = l.start;
        if prev_end + GAP > at {
            at = (prev_end + GAP).min(l.start + MAX_DELAY);
        }
        prev_end = prev_end.max(at + len);
        out.push(at);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(a: f64, b: f64, t: &str) -> Line {
        Line::new(a, b, t)
    }

    #[test]
    fn cleaning_drops_what_cannot_be_spoken_and_sorts() {
        let got = clean(vec![
            l(5.0, 6.0, "  later\nline "),
            l(f64::NAN, 1.0, "nan"),
            l(1.0, f64::INFINITY, "inf"),
            l(2.0, 1.0, "backwards"),
            l(3.0, 4.0, " ... "),
            l(-4.0, -1.0, "before zero"),
            l(1e300, 1e301, "far"),
        ]);
        let texts: Vec<&str> = got.iter().map(|x| x.text.as_str()).collect();
        assert_eq!(texts, ["before zero", "backwards", "later line", "far"]);
        assert_eq!((got[0].start, got[0].end), (0.0, 0.0));
        assert_eq!((got[1].start, got[1].end), (2.0, 2.0), "an end before the start is the start");
        assert!(got[3].start <= MAX_TIME && got[3].end <= MAX_TIME);
        let long = "word ".repeat(1000);
        let c = clean(vec![l(0.0, 1.0, &long)]);
        assert!(c[0].text.chars().count() <= MAX_LINE_CHARS && c[0].text.ends_with("word"));
        assert_eq!(clean(vec![l(0.0, 1.0, "日本語")]).len(), 1, "any letters count");
        assert!(clean(vec![]).is_empty());
    }

    #[test]
    fn pages_join_into_sentences() {
        let lines = clean(vec![l(0.0, 1.5, "So today we"), l(1.6, 3.0, "talk about rice."), l(3.1, 4.0, "Next."), l(9.0, 10.0, "after a pause")]);
        let s = sentences(&lines, JOIN_GAP, JOIN_MAX);
        let texts: Vec<&str> = s.iter().map(|x| x.text.as_str()).collect();
        assert_eq!(texts, ["So today we talk about rice.", "Next.", "after a pause"]);
        assert_eq!((s[0].start, s[0].end), (0.0, 3.0));
        // Too long together: kept apart.
        let long = clean(vec![l(0.0, 8.0, "a"), l(8.1, 16.0, "b")]);
        assert_eq!(sentences(&long, JOIN_GAP, JOIN_MAX).len(), 2);
    }

    #[test]
    fn a_long_line_is_sped_up_within_the_limit() {
        assert_eq!(speedup(2.0, 3.0), 1.0, "fits");
        assert!((speedup(3.6, 3.0) - 1.2).abs() < 1e-9);
        assert_eq!(speedup(10.0, 3.0), MAX_SPEEDUP, "never faster than the limit");
        assert_eq!(speedup(f64::NAN, 3.0), 1.0);
        assert_eq!(speedup(2.0, 0.0), MAX_SPEEDUP);
        assert_eq!(speedup(2.0, f64::NAN), MAX_SPEEDUP);
        assert_eq!(speedup(-1.0, 3.0), 1.0);
    }

    #[test]
    fn room_runs_to_the_next_line() {
        let lines = vec![l(0.0, 1.0, "a"), l(2.5, 3.0, "b"), l(2.5, 4.0, "c"), l(6.0, 7.0, "d")];
        assert_eq!(room(&lines, 0), 2.5);
        assert_eq!(room(&lines, 1), MIN_ROOM, "the next one starts at the same time");
        assert_eq!(room(&lines, 3), 1.0 + TAIL);
        assert_eq!(room(&lines, 99), MIN_ROOM);
    }

    /// Every line runs long: each waits for the one before by at most MAX_DELAY, so the 100th
    /// line is no later than the first.
    #[test]
    fn long_lines_never_drift_later_and_later() {
        let lines: Vec<Line> = (0..100).map(|i| l(i as f64 * 2.0, i as f64 * 2.0 + 1.8, "x")).collect();
        let lens = vec![2.5; 100];
        let at = place(&lines, &lens);
        for (i, a) in at.iter().enumerate() {
            let own = lines[i].start;
            assert!(*a >= own && *a <= own + MAX_DELAY + 1e-9, "line {i} at {a}, its own {own}");
        }
        // Lines that fit start exactly on time.
        let at = place(&lines, &vec![1.0; 100]);
        assert!(at.iter().zip(&lines).all(|(a, l)| *a == l.start));
    }

    #[test]
    fn odd_timings_do_not_panic() {
        let lines = vec![l(5.0, 5.0, "a"), l(5.0, 5.0, "b"), l(4.0, 1.0, "c")];
        let at = place(&lines, &[f64::NAN, -3.0]);
        assert_eq!(at.len(), 3);
        assert!(at.iter().all(|a| a.is_finite()));
        assert!(place(&[], &[]).is_empty());
        for i in 0..3 {
            assert!(room(&lines, i) >= MIN_ROOM);
        }
    }
}

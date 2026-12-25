//! Filler detection for Edit ▸ Clean Up ▸ Remove Filler Words: what to cut, in media time.
//!
//! Recognisers drop most "um"s, so fillers are found **acoustically**: a voiced stretch between
//! two words that no word covers, as loud as speech, steady (a held vowel or nasal), voiced (few
//! zero crossings, unlike a breath), set off from both words by a dip, and 150–800 ms long. Fillers the transcript kept, immediate repetitions (stutters, including
//! "th- the" fragments) and, optionally, discourse words ("you know,", "basically") come from
//! the transcript. Each hit's range is what gets cut: the hit plus padding, or with
//! `with_pause` the pause around it too (a short natural gap stays).

use effectcraft_project::captions::{Transcript, Word};
use effectcraft_time::Tick;

use crate::clean::is_filler;
use crate::silence::{Envelope, HOP};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Filler,
    Stutter,
    Discourse,
}

impl Kind {
    pub fn id(self) -> &'static str {
        match self {
            Kind::Filler => "filler",
            Kind::Stutter => "stutter",
            Kind::Discourse => "discourse",
        }
    }
}

/// One thing to cut (media time).
#[derive(Clone, Debug, PartialEq)]
pub struct Hit {
    pub kind: Kind,
    /// The range cut: `[start, end)`.
    pub start: Tick,
    pub end: Tick,
    /// What was heard (`"um"`, `"the the"`, or `"(um)"` for an acoustic filler).
    pub text: String,
    /// Up to three words before and after, for the list.
    pub before: String,
    pub after: String,
    /// Found in the audio rather than the transcript.
    pub acoustic: bool,
    /// Where the thing itself starts (its first word, or the held sound), independent of
    /// padding: the hit's identity in the dialog.
    pub at: Tick,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FillerOpts {
    pub fillers: bool,
    pub stutters: bool,
    pub discourse: bool,
    /// Extra cut around a hit (seconds), never into a neighbouring word.
    pub pad: f64,
    /// Also cut the pause around a hit, keeping [`KEEP_PAUSE`] of it.
    pub with_pause: bool,
}

impl Default for FillerOpts {
    fn default() -> Self {
        FillerOpts { fillers: true, stutters: true, discourse: false, pad: 0.03, with_pause: true }
    }
}

/// The pause left where a hit and its surrounding pause were cut (seconds, split either side).
pub const KEEP_PAUSE: f64 = 0.16;
/// Acoustic fillers: shortest and longest held sound (seconds).
const MIN_HELD: f64 = 0.15;
const MAX_HELD: f64 = 0.8;
/// A held sound is at most this far below the median speech level (dB).
const BELOW_SPEECH: f32 = 14.0;
/// …and its level varies by less than this (standard deviation, dB).
const STEADY: f32 = 5.0;
/// Dips shorter than this (windows) don't end a held sound.
const BRIDGE: usize = 3;
/// Voiced: fewer zero crossings per second than this (breaths and "s"/"sh" have thousands).
const VOICED_ZCR: f32 = 1500.0;
/// Quiet windows needed between a word and a held sound (a word's own tail isn't a filler).
const DIP: usize = 3;
/// Gaps between words longer than this are pauses, not hesitations (seconds).
const MAX_GAP: f64 = 2.5;

/// Words that are often meant twice ("had had", "very very").
const REPEATABLE: &[&str] = &["had", "that", "very", "really", "so", "no", "yes", "yeah", "bye", "ha", "hey", "go", "well", "now", "is"];
/// Discourse words cut whenever they appear.
const DISCOURSE_ALWAYS: &[&str] = &["basically", "literally", "actually"];
/// Discourse words and phrases cut only when set off by commas ("like," / ", you know").
const DISCOURSE_COMMA: &[&[&str]] = &[&["like"], &["you", "know"], &["i", "mean"], &["so"], &["right"]];

fn bare(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'').to_lowercase()
}

fn ends_clause(w: &str) -> bool {
    w.trim_end().ends_with([',', '.', ';', ':', '?', '!', '—', '…'])
}

/// Up to three words before word `i0` and after word `i1`.
fn context(words: &[Word], i0: usize, i1: usize) -> (String, String) {
    let join = |s: &[Word]| s.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    let i0 = i0.min(words.len());
    let before = join(&words[i0.saturating_sub(3)..i0]);
    let after = join(words.get(i1 + 1..(i1 + 4).min(words.len())).unwrap_or(&[]));
    (before, after)
}

/// The median level (dBFS) inside words in `[a, b)`, from the envelope's analysed windows.
fn speech_level(words: &[Word], env: &Envelope, a: Tick, b: Tick) -> Option<f32> {
    let mut v: Vec<f32> = vec![];
    for w in words.iter().filter(|w| w.end > a && w.start < b) {
        let (i0, i1) = (Envelope::index(w.start.seconds()), Envelope::index(w.end.seconds()));
        v.extend((i0..i1).filter_map(|i| env.db.get(i).copied()).filter(|x| !x.is_nan()));
    }
    if v.len() < 10 {
        return None;
    }
    v.sort_by(|x, y| x.total_cmp(y));
    v.get(v.len() / 2).copied()
}

/// Held voiced runs in `[a, b)` (seconds) at or above `level`: (start, end) seconds.
fn held_runs(env: &Envelope, a: f64, b: f64, level: f32) -> Vec<(f64, f64)> {
    let (i0, i1) = (Envelope::index(a), Envelope::index(b));
    let mut runs: Vec<(usize, usize)> = vec![]; // (first, last loud window)
    let mut run: Option<(usize, usize)> = None;
    for i in i0..i1 {
        let loud = env.db.get(i).is_some_and(|v| !v.is_nan() && *v >= level);
        match (run, loud) {
            (None, true) => run = Some((i, i)),
            (Some((f, _)), true) => run = Some((f, i)),
            (Some((f, l)), false) if i - l > BRIDGE => {
                runs.push((f, l));
                run = None;
            }
            _ => {}
        }
    }
    runs.extend(run);
    runs.into_iter()
        .filter(|&(f, l)| {
            let len = (l + 1 - f) as f64 * HOP;
            // Touching either word: that word's own tail or onset.
            if !(MIN_HELD..=MAX_HELD).contains(&len) || f < i0 + DIP || l + DIP >= i1 {
                return false;
            }
            let z: Vec<f32> = (f..=l).filter_map(|i| env.zcr.get(i).copied()).filter(|x| !x.is_nan()).collect();
            if !z.is_empty() && z.iter().sum::<f32>() / z.len() as f32 > VOICED_ZCR {
                return false;
            }
            let v: Vec<f32> = (f..=l).filter_map(|i| env.db.get(i).copied()).filter(|x| !x.is_nan() && *x >= level).collect();
            let n = v.len().max(1) as f32;
            let mean = v.iter().sum::<f32>() / n;
            let sd = (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f32>() / n).sqrt();
            sd < STEADY
        })
        .map(|(f, l)| (f as f64 * HOP, (l + 1) as f64 * HOP))
        .collect()
}

/// Cut range for something spanning `[a, b)` between the word ending at `prev` and the one
/// starting at `next` (seconds).
fn cut_range(a: f64, b: f64, prev: Option<f64>, next: Option<f64>, o: &FillerOpts) -> (f64, f64) {
    let lo = prev.unwrap_or(f64::NEG_INFINITY).min(a);
    let hi = next.unwrap_or(f64::INFINITY).max(b);
    let (mut x, mut y) = ((a - o.pad).max(lo), (b + o.pad).min(hi));
    if o.with_pause && prev.is_some() && next.is_some() && hi - lo > KEEP_PAUSE {
        x = x.min(lo + KEEP_PAUSE / 2.0);
        y = y.max(hi - KEEP_PAUSE / 2.0);
    }
    (x, y)
}

/// Everything to cut in media `[a, b)` of `t` (a clip's span). `env` is the clip audio's
/// envelope (acoustic fillers need it; without it only transcript hits are found).
pub fn find(t: &Transcript, env: Option<&Envelope>, a: Tick, b: Tick, o: &FillerOpts) -> Vec<Hit> {
    let w = &t.words;
    let sec = |x: Tick| x.seconds();
    let prev_end = |i: usize| i.checked_sub(1).and_then(|k| w.get(k)).map(|p| sec(p.end));
    let next_start = |i: usize| w.get(i + 1).map(|n| sec(n.start));
    let mut hits: Vec<Hit> = vec![];
    let mut push = |kind, (x, y): (f64, f64), i0: usize, i1: usize| {
        let (before, after) = context(w, i0, i1);
        let text = w[i0..=i1].iter().map(|x| x.text.as_str()).collect::<Vec<_>>().join(" ");
        let at = w[i0].start;
        hits.push(Hit { kind, start: Tick::from_seconds_f64(x), end: Tick::from_seconds_f64(y), text, before, after, acoustic: false, at });
    };
    let mut i = 0;
    while i < w.len() {
        let word = &w[i];
        if word.end <= a || word.start >= b {
            i += 1;
            continue;
        }
        let me = bare(&word.text);
        // Fillers the recogniser kept.
        if o.fillers && (word.filler || is_filler(&word.text)) {
            push(Kind::Filler, cut_range(sec(word.start), sec(word.end), prev_end(i), next_start(i), o), i, i);
            i += 1;
            continue;
        }
        // Stutters: "the the", "I I", "th- the".
        if o.stutters
            && let Some(n) = w.get(i + 1)
        {
            let nb = bare(&n.text);
            let close = sec(n.start) - sec(word.end) < 0.6;
            let repeat = !me.is_empty() && me == nb && !REPEATABLE.contains(&me.as_str()) && !ends_clause(&word.text);
            let fragment = word.text.trim_end().ends_with('-') && !me.is_empty() && nb.starts_with(&me) && nb.len() > me.len();
            if close && (repeat || fragment) {
                // Cut the first, up to the second's onset.
                let lo = prev_end(i).unwrap_or(f64::NEG_INFINITY);
                let x = (sec(word.start) - o.pad).max(lo);
                let y = sec(n.start) - 0.01;
                if y > x {
                    push(Kind::Stutter, (x, y), i, i + 1);
                }
                i += 1;
                continue;
            }
        }
        // Discourse words.
        if o.discourse {
            if DISCOURSE_ALWAYS.contains(&me.as_str()) {
                push(Kind::Discourse, cut_range(sec(word.start), sec(word.end), prev_end(i), next_start(i), o), i, i);
                i += 1;
                continue;
            }
            let after_comma = i.checked_sub(1).and_then(|k| w.get(k)).is_some_and(|p| p.text.trim_end().ends_with(','));
            let found = DISCOURSE_COMMA.iter().find(|ph| {
                let whole = ph.iter().enumerate().all(|(k, p)| w.get(i + k).is_some_and(|x| bare(&x.text) == *p));
                // Set off by commas: "like, …" / "…, you know."
                whole && w.get(i + ph.len() - 1).is_some_and(|last| last.text.trim_end().ends_with(',') || (after_comma && ends_clause(&last.text)))
            });
            if let Some(ph) = found {
                let j = i + ph.len() - 1;
                push(Kind::Discourse, cut_range(sec(word.start), sec(w[j].end), prev_end(i), next_start(j), o), i, j);
                i = j + 1;
                continue;
            }
        }
        i += 1;
    }
    // Acoustic fillers: held sounds in the gaps between words.
    if o.fillers
        && let Some(env) = env
        && let Some(speech) = speech_level(w, env, a, b)
    {
        let level = speech - BELOW_SPEECH;
        // (start, end, index of the word before)
        let mut held: Vec<(f64, f64, usize)> = vec![];
        for (k, pair) in w.windows(2).enumerate() {
            let (p, n) = (&pair[0], &pair[1]);
            let (g0, g1) = (sec(p.end), sec(n.start));
            if p.end < a || n.start > b || g1 - g0 < MIN_HELD || g1 - g0 > MAX_GAP {
                continue;
            }
            for (x, y) in held_runs(env, g0, g1, level) {
                held.push((x, y, k));
            }
        }
        // The recogniser's own residual, when it reported one.
        for &(x, y) in &t.residual {
            let (x, y) = (sec(x), sec(y));
            let k = w.partition_point(|q| sec(q.end) <= x);
            if x >= sec(a) && y <= sec(b) && k > 0 && k < w.len() && (MIN_HELD..=MAX_HELD).contains(&(y - x)) {
                held.push((x, y, k - 1));
            }
        }
        held.sort_by(|p, q| p.0.total_cmp(&q.0));
        for (x, y, k) in held {
            let (xt, yt) = (Tick::from_seconds_f64(x), Tick::from_seconds_f64(y));
            if hits.iter().any(|h| h.start < yt && xt < h.end) {
                continue;
            }
            let r = cut_range(x, y, w.get(k).map(|p| sec(p.end)), w.get(k + 1).map(|n| sec(n.start)), o);
            let (before, after) = context(w, k + 1, k);
            hits.push(Hit {
                kind: Kind::Filler,
                start: Tick::from_seconds_f64(r.0),
                end: Tick::from_seconds_f64(r.1),
                text: "(um)".into(),
                before,
                after,
                acoustic: true,
                at: xt,
            });
        }
    }
    hits.retain(|h| h.end > h.start && h.start >= a && h.end <= b);
    hits.sort_by_key(|h| h.start);
    hits
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(s: f64) -> Tick {
        Tick::from_seconds_f64(s)
    }

    fn transcript(words: &[(&str, f64, f64)]) -> Transcript {
        Transcript {
            words: words
                .iter()
                .map(|(x, a, b)| {
                    let mut w = Word::new(x, t(*a), t(*b));
                    w.filler = is_filler(x);
                    w
                })
                .collect(),
            covered: vec![(t(0.0), t(20.0))],
            ..Default::default()
        }
    }

    /// −20 dB inside `loud`, −70 dB elsewhere; `wobble` spans alternate −12 / −32 dB. Voiced
    /// (200 crossings a second) everywhere.
    fn envelope(loud: &[(f64, f64)], wobble: &[(f64, f64)]) -> Envelope {
        let n = (20.0 / HOP) as usize;
        let db = (0..n)
            .map(|i| {
                let s = i as f64 * HOP + HOP / 2.0;
                if wobble.iter().any(|(a, b)| s >= *a && s < *b) {
                    if i % 2 == 0 { -12.0 } else { -32.0 }
                } else if loud.iter().any(|(a, b)| s >= *a && s < *b) {
                    -20.0
                } else {
                    -70.0
                }
            })
            .collect::<Vec<f32>>();
        let zcr = vec![200.0; db.len()];
        Envelope { db, zcr }
    }

    const TALK: &[(&str, f64, f64)] = &[("So", 0.2, 0.5), ("the", 0.6, 0.75), ("river", 0.8, 1.2), ("runs", 2.0, 2.4), ("south.", 2.5, 3.0)];

    fn spans() -> Vec<(f64, f64)> {
        TALK.iter().map(|w| (w.1, w.2)).collect()
    }

    #[test]
    fn a_held_sound_between_words_is_a_filler() {
        let tr = transcript(TALK);
        // A 300 ms steady "uhh" at 1.45 s in the 0.8 s gap after "river".
        let mut loud = spans();
        loud.push((1.45, 1.75));
        let env = envelope(&loud, &[]);
        let o = FillerOpts { with_pause: false, ..Default::default() };
        let h = find(&tr, Some(&env), t(0.0), t(10.0), &o);
        assert_eq!(h.len(), 1, "{h:?}");
        assert!(h[0].acoustic && h[0].kind == Kind::Filler);
        assert!((h[0].start.seconds() - 1.42).abs() < 0.015 && (h[0].end.seconds() - 1.78).abs() < 0.015, "{h:?}");
        assert_eq!(h[0].before, "So the river");
        assert_eq!(h[0].after, "runs south.");
        // With the pause: everything from "river" to "runs" but a short natural gap.
        let h = find(&tr, Some(&env), t(0.0), t(10.0), &FillerOpts::default());
        assert!((h[0].start.seconds() - (1.2 + KEEP_PAUSE / 2.0)).abs() < 0.002, "{h:?}");
        assert!((h[0].end.seconds() - (2.0 - KEEP_PAUSE / 2.0)).abs() < 0.002, "{h:?}");
    }

    #[test]
    fn quiet_short_or_unsteady_sounds_are_not_fillers() {
        let tr = transcript(TALK);
        let o = FillerOpts::default();
        // A breath 30 dB under speech.
        let mut env = envelope(&spans(), &[]);
        for v in &mut env.db[145..175] {
            *v = -50.0;
        }
        assert!(find(&tr, Some(&env), t(0.0), t(10.0), &o).is_empty());
        // A 100 ms click.
        let mut loud = spans();
        loud.push((1.5, 1.6));
        assert!(find(&tr, Some(&envelope(&loud, &[])), t(0.0), t(10.0), &o).is_empty());
        // A loud breath: noise, thousands of crossings a second.
        let mut loud = spans();
        loud.push((1.45, 1.75));
        let mut env = envelope(&loud, &[]);
        for z in &mut env.zcr[145..175] {
            *z = 5000.0;
        }
        assert!(find(&tr, Some(&env), t(0.0), t(10.0), &o).is_empty());
        // A word's drawn-out tail running into the gap.
        let mut loud = spans();
        loud.push((1.2, 1.5));
        assert!(find(&tr, Some(&envelope(&loud, &[])), t(0.0), t(10.0), &o).is_empty());
        // Unsteady (a burst of consonants, laughter).
        assert!(find(&tr, Some(&envelope(&spans(), &[(1.45, 1.75)])), t(0.0), t(10.0), &o).is_empty());
        // Outside the clip's span.
        let mut loud = spans();
        loud.push((1.45, 1.75));
        assert!(find(&tr, Some(&envelope(&loud, &[])), t(1.9), t(10.0), &o).is_empty());
    }

    #[test]
    fn transcript_fillers_stutters_and_discourse_words() {
        let tr = transcript(&[
            ("I", 0.0, 0.1),
            ("I", 0.2, 0.3),
            ("think,", 0.35, 0.7),
            ("um,", 0.9, 1.2),
            ("we", 1.4, 1.5),
            ("had", 1.55, 1.7),
            ("had", 1.75, 1.9),
            ("th-", 2.0, 2.1),
            ("the", 2.2, 2.35),
            ("best,", 2.4, 2.8),
            ("you", 2.9, 3.0),
            ("know,", 3.0, 3.2),
            ("basically", 3.3, 3.8),
            ("time.", 3.9, 4.3),
        ]);
        let o = FillerOpts { with_pause: false, pad: 0.0, ..Default::default() };
        let h = find(&tr, None, t(0.0), t(10.0), &o);
        let got: Vec<(Kind, &str)> = h.iter().map(|x| (x.kind, x.text.as_str())).collect();
        assert_eq!(got, vec![(Kind::Stutter, "I I"), (Kind::Filler, "um,"), (Kind::Stutter, "th- the")], "{h:?}");
        // The stutter's first word goes, up to the second's onset.
        assert!(h[0].start.seconds().abs() < 1e-6 && (h[0].end.seconds() - 0.19).abs() < 1e-6, "{h:?}");
        assert!((h[1].start.seconds() - 0.9).abs() < 1e-6 && (h[1].end.seconds() - 1.2).abs() < 1e-6, "{h:?}");
        let o = FillerOpts { discourse: true, ..o };
        let got: Vec<String> = find(&tr, None, t(0.0), t(10.0), &o).into_iter().filter(|x| x.kind == Kind::Discourse).map(|x| x.text).collect();
        assert_eq!(got, vec!["you know,", "basically"]);
        // Padding never reaches into a neighbouring word.
        let o = FillerOpts { pad: 0.5, with_pause: false, ..Default::default() };
        let h = find(&tr, None, t(0.0), t(10.0), &o);
        let um = h.iter().find(|x| x.text == "um,").map(|x| (x.start.seconds(), x.end.seconds()));
        assert_eq!(um, Some((0.7, 1.4)));
    }
}

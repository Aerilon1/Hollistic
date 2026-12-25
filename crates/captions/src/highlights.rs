//! Find highlights: the strongest stretches of a transcript, as 15-60 s clips.
//!
//! A heuristic, no model. The words are cut into sentences (a sentence end, a change of speaker or
//! a pause of [`HARD_PAUSE`] ends one); every run of whole sentences between `min` and `max`
//! seconds is a candidate, so a highlight always starts at a sentence's first word and ends at a
//! sentence's last. A candidate scores for:
//!
//! - **emphasis**: the words [`crate::emphasis::pick`] picks (numbers, proper nouns, long content
//!   words, louder or slower words), counted against the square root of its length: a stretch
//!   that keeps up its density scores more the longer it is (the whole strong part, not its first
//!   15 s), while dull sentences added to it lower its score;
//! - **pace**: words per second against the whole transcript's (livelier talk; clamped);
//! - **speech**: how much of it is spoken (long pauses are dull);
//! - **one speaker**: the share of its words its main speaker says (one person's run);
//! - **quotes** ([`crate::quotes::detect`]) and **loudness** against the transcript's median
//!   level, a little each;
//! - **a clean end** (its last word ends a sentence by punctuation, not by a pause).
//!
//! The best candidates are taken greedily, highest score first, none overlapping another. Pure and
//! deterministic: the same words give the same highlights.

use crate::emphasis::{self, Cand};
use crate::segment::sentence_end;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

/// One word, in time order (seconds, any origin).
#[derive(Clone, Copy, Debug)]
pub struct HWord<'a> {
    /// The transcript's text (with punctuation).
    pub text: &'a str,
    pub start: f64,
    pub end: f64,
    /// Who says it, when known.
    pub speaker: Option<u32>,
    /// Its level in dBFS, when known.
    pub level: Option<f32>,
}

/// What [`find`] looks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    /// Shortest highlight (seconds).
    pub min: f64,
    /// Longest highlight (seconds).
    pub max: f64,
    /// How many to return at most.
    pub count: usize,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { min: 15.0, max: 60.0, count: 5 }
    }
}

/// One suggested stretch: its words `first..=last`, its seconds and its score (higher is better).
#[derive(Clone, Debug, PartialEq)]
pub struct Highlight {
    pub first: usize,
    pub last: usize,
    pub start: f64,
    pub end: f64,
    pub score: f64,
}

/// A pause at least this long ends a sentence even without punctuation (seconds).
pub const HARD_PAUSE: f64 = 2.0;

/// A sentence: its words `a..=b`.
#[derive(Clone, Copy, Debug)]
struct Sentence {
    a: usize,
    b: usize,
    /// It ends at punctuation (not at a pause or a change of speaker).
    clean: bool,
}

fn sentences(words: &[HWord]) -> Vec<Sentence> {
    let mut out = vec![];
    let mut from = 0;
    for (i, w) in words.iter().enumerate() {
        let next = words.get(i + 1);
        let punct = sentence_end(w.text);
        let pause = next.is_some_and(|n| n.start - w.end >= HARD_PAUSE);
        let other = next.is_some_and(|n| n.speaker.is_some() && w.speaker.is_some() && n.speaker != w.speaker);
        if punct || pause || other || next.is_none() {
            out.push(Sentence { a: from, b: i, clean: punct });
            from = i + 1;
        }
    }
    out
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    let hi = v.get(n / 2).copied()?;
    Some(if n % 2 == 1 { hi } else { (v.get(n / 2 - 1).copied().unwrap_or(hi) + hi) / 2.0 })
}

/// Running sums over the words (index `i` holds the sum of words `..i`).
struct Sums {
    picks: Vec<f64>,
    quotes: Vec<f64>,
    spoken: Vec<f64>,
    level: Vec<f64>,
    levelled: Vec<f64>,
}

impl Sums {
    fn of(words: &[HWord]) -> Self {
        let cands: Vec<Cand> = words.iter().map(|w| Cand { text: w.text, start: w.start, end: w.end, level: w.level }).collect();
        let picked = emphasis::pick(&cands);
        let texts: Vec<&str> = words.iter().map(|w| w.text).collect();
        let quoted = crate::quotes::detect(&texts);
        let run = |f: &dyn Fn(usize, &HWord) -> f64| {
            let mut v = Vec::with_capacity(words.len() + 1);
            let mut acc = 0.0;
            v.push(acc);
            for (i, w) in words.iter().enumerate() {
                acc += f(i, w);
                v.push(acc);
            }
            v
        };
        Sums {
            picks: run(&|i, _| f64::from(u8::from(picked.get(i).copied().unwrap_or(false)))),
            quotes: run(&|i, _| f64::from(u8::from(quoted.get(i).copied().unwrap_or(false)))),
            spoken: run(&|_, w| (w.end - w.start).clamp(0.0, 10.0)),
            level: run(&|_, w| w.level.filter(|l| l.is_finite()).map_or(0.0, f64::from)),
            levelled: run(&|_, w| f64::from(u8::from(w.level.is_some_and(f32::is_finite)))),
        }
    }

    /// Words `a..=b`'s sum in `v`.
    fn of_range(v: &[f64], a: usize, b: usize) -> f64 {
        v.get(b + 1).copied().unwrap_or(0.0) - v.get(a).copied().unwrap_or(0.0)
    }
}

/// The share of words `a..=b` its most frequent speaker says (1 when no word has a speaker).
fn main_speaker_share(words: &[HWord], a: usize, b: usize) -> f64 {
    let Some(span) = words.get(a..=b) else { return 0.0 };
    let mut counts: Vec<(u32, usize)> = vec![];
    let mut known = 0usize;
    for s in span.iter().filter_map(|w| w.speaker) {
        known += 1;
        match counts.iter_mut().find(|c| c.0 == s) {
            Some(c) => c.1 += 1,
            None => counts.push((s, 1)),
        }
    }
    if known == 0 {
        return 1.0;
    }
    counts.iter().map(|c| c.1).max().unwrap_or(0) as f64 / span.len().max(1) as f64
}

/// The scored candidates of a transcript, by start sentence.
struct Scorer<'a, 'w> {
    words: &'a [HWord<'w>],
    sents: Vec<Sentence>,
    sums: Sums,
    /// The whole transcript's pace: words per second of speech span.
    base_rate: f64,
    base_level: Option<f64>,
    min: f64,
    max: f64,
}

impl<'a, 'w> Scorer<'a, 'w> {
    fn new(words: &'a [HWord<'w>], o: &Opts) -> Option<Self> {
        if words.is_empty() || o.count == 0 || !o.min.is_finite() || !o.max.is_finite() {
            return None;
        }
        let min = o.min.max(1.0);
        let max = o.max.max(min);
        let span_all = words.last().map_or(0.0, |w| w.end) - words.first().map_or(0.0, |w| w.start);
        let base_rate = if span_all > 0.0 { words.len() as f64 / span_all } else { 0.0 };
        let base_level = median(words.iter().filter_map(|w| w.level).filter(|l| l.is_finite()).map(f64::from).collect());
        Some(Scorer { words, sents: sentences(words), sums: Sums::of(words), base_rate, base_level, min, max })
    }

    /// The candidates starting at sentence `si` (every run of whole sentences `min..=max` long).
    fn runs(&self, si: usize) -> Vec<Highlight> {
        let (words, sums) = (self.words, &self.sums);
        let mut out = vec![];
        let Some(s) = self.sents.get(si) else { return out };
        let Some(start) = words.get(s.a).map(|w| w.start) else { return out };
        for e in self.sents.iter().skip(si) {
            let Some(end) = words.get(e.b).map(|w| w.end) else { continue };
            let dur = end - start;
            if dur > self.max {
                break;
            }
            if dur < self.min {
                continue;
            }
            let n = (e.b + 1).saturating_sub(s.a) as f64;
            let emph = 0.5 * Sums::of_range(&sums.picks, s.a, e.b) / (dur / 10.0).sqrt();
            let pace = if self.base_rate > 0.0 { (n / dur / self.base_rate - 1.0).clamp(-0.5, 0.5) } else { 0.0 };
            let speech = (Sums::of_range(&sums.spoken, s.a, e.b) / dur).clamp(0.0, 1.0);
            let speaker = main_speaker_share(words, s.a, e.b);
            let quotes = Sums::of_range(&sums.quotes, s.a, e.b) / n.max(1.0);
            let levelled = Sums::of_range(&sums.levelled, s.a, e.b);
            let loud = match self.base_level {
                Some(m) if levelled > 0.0 => ((Sums::of_range(&sums.level, s.a, e.b) / levelled - m) / 6.0).clamp(-1.0, 1.0),
                _ => 0.0,
            };
            let clean = if e.clean { 0.3 } else { 0.0 };
            let score = emph + pace + speech + 0.5 * speaker + 0.3 * quotes + 0.3 * loud + clean;
            out.push(Highlight { first: s.a, last: e.b, start, end, score });
        }
        out
    }
}

/// The ranking, best first: the higher score, then the earlier start, the earlier end (then the
/// earlier words, the order the candidates were listed in).
fn rank(a: &Highlight, b: &Highlight) -> Ordering {
    b.score.total_cmp(&a.score).then(a.start.total_cmp(&b.start)).then(a.end.total_cmp(&b.end)).then(a.first.cmp(&b.first)).then(a.last.cmp(&b.last))
}

/// `c` overlaps one of `picks`.
fn overlaps(c: &Highlight, picks: &[Highlight]) -> bool {
    !picks.iter().all(|h| c.end <= h.start || c.start >= h.end)
}

/// A start sentence's best candidate (and the sentence), in a max-heap by [`rank`].
struct Best(Highlight, usize);

impl PartialEq for Best {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Best {}
impl PartialOrd for Best {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Best {
    fn cmp(&self, o: &Self) -> Ordering {
        rank(&o.0, &self.0)
    }
}

/// The ranked highlights of `words` (time-ordered), best first.
///
/// The same highlights as ranking every candidate ([`find_exhaustive`]) with
/// one candidate kept per start sentence: the heap holds each start's best that clears the picks so
/// far. A pick only takes candidates away, so a start's entry is never worse than its best, and an
/// entry a pick overlaps is replaced by its start's next best when it comes up.
pub fn find(words: &[HWord], o: &Opts) -> Vec<Highlight> {
    let Some(sc) = Scorer::new(words, o) else { return vec![] };
    let best = |si: usize, picks: &[Highlight]| sc.runs(si).into_iter().filter(|c| !overlaps(c, picks)).min_by(rank).map(|c| Best(c, si));
    let mut heap: BinaryHeap<Best> = (0..sc.sents.len()).filter_map(|si| best(si, &[])).collect();
    let mut out: Vec<Highlight> = vec![];
    while out.len() < o.count {
        let Some(Best(c, si)) = heap.pop() else { break };
        if overlaps(&c, &out) {
            heap.extend(best(si, &out));
        } else {
            out.push(c);
        }
    }
    out
}

/// Every candidate ranked, then taken greedily, highest first and none overlapping another: what
/// [`find`] returns, with all candidates in memory at once (the tests' reference).
#[doc(hidden)]
pub fn find_exhaustive(words: &[HWord], o: &Opts) -> Vec<Highlight> {
    let Some(sc) = Scorer::new(words, o) else { return vec![] };
    let mut cands: Vec<Highlight> = (0..sc.sents.len()).flat_map(|si| sc.runs(si)).collect();
    cands.sort_by(rank);
    let mut out: Vec<Highlight> = vec![];
    for c in cands {
        if out.len() >= o.count {
            break;
        }
        if !overlaps(&c, &out) {
            out.push(c);
        }
    }
    out
}

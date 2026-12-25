//! Automatic emphasis: which words of a stream stand out. Deterministic (the same
//! words give the same picks on every sync), at most one word in six (no window of six words holds
//! two picks), and only from what the words carry: their text, their times and, when the
//! recogniser kept it, how loud they were said ([`effectcraft_project::captions::Word::level`]).
//!
//! A word scores for being a number, a proper noun (capitalised in the middle of a sentence), a
//! long content word (8+ letters, not on a short list of weak ones), said 6 dB louder than the
//! median of the words within 2 s, or said slower (time per character 1.5× that median). The
//! highest scores are taken, earliest first on a tie, skipping a word within five words of one
//! already taken.

/// One word of a stream, as the picker sees it.
#[derive(Clone, Copy, Debug)]
pub struct Cand<'a> {
    /// The transcript's text (with punctuation).
    pub text: &'a str,
    /// Seconds (the stream's, any origin).
    pub start: f64,
    pub end: f64,
    /// Level in dBFS, when known.
    pub level: Option<f32>,
}

/// Words 8 letters or longer that carry little (they are not picked for their length).
const WEAK: &[&str] = &[
    "actually",
    "basically",
    "because",
    "between",
    "something",
    "everything",
    "anything",
    "nothing",
    "everyone",
    "someone",
    "anyone",
    "whatever",
    "whenever",
    "wherever",
    "whoever",
    "although",
    "however",
    "probably",
    "honestly",
    "literally",
    "definitely",
    "generally",
    "especially",
    "sometimes",
    "obviously",
    "different",
    "together",
    "through",
    "throughout",
    "without",
    "whether",
    "another",
    "anymore",
    "already",
    "meanwhile",
];

/// The loudness a word needs over its neighbourhood (dB).
pub const LOUDER_DB: f32 = 6.0;
/// How much slower than its neighbourhood a word is said to count (time per character).
pub const SLOWER: f64 = 1.5;
/// Words around a word that give its neighbourhood (seconds either side).
pub const NEIGHBOURHOOD: f64 = 2.0;
/// No two picks are closer than this many words.
pub const SPACING: usize = 6;

fn core(t: &str) -> &str {
    t.trim_matches(|c: char| !c.is_alphanumeric())
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    v.retain(|x| x.is_finite());
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

/// Which words are picked.
pub fn pick(words: &[Cand]) -> Vec<bool> {
    let mid = |w: &Cand| (w.start + w.end) / 2.0;
    let per_char = |w: &Cand| (w.end - w.start).max(0.0) / core(w.text).chars().count().max(1) as f64;
    let mut score = vec![0.0f64; words.len()];
    // The words by their middles, so a word's neighbourhood is a binary
    // search away (it scanned every word of the stream for each word: an hour of talk is ~10k
    // words, 100M steps on every sync).
    let mut by_mid: Vec<(f64, usize)> = words.iter().enumerate().map(|(i, w)| (mid(w), i)).collect();
    by_mid.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    for (i, w) in words.iter().enumerate() {
        let c = core(w.text);
        let letters = c.chars().filter(|ch| ch.is_alphabetic()).count();
        if c.is_empty() {
            continue;
        }
        let lower = c.to_lowercase();
        let starts_sentence = i == 0 || words.get(i - 1).is_some_and(|p| crate::format::ends_sentence(p.text));
        // A number.
        if crate::format::is_number(c) && lower != "one" {
            score[i] += 5.0;
        }
        // A proper noun: capitalised in the middle of a sentence (not "I").
        let mut chars = c.chars();
        let capital = chars.next().is_some_and(char::is_uppercase);
        if capital && !starts_sentence && letters >= 2 && !(lower == "i" || lower.starts_with("i'") || lower.starts_with("i’")) {
            score[i] += 4.0;
        }
        // A long content word.
        if letters >= 8 && !WEAK.contains(&lower.as_str()) && !crate::format::is_number(c) {
            score[i] += 2.0 + ((letters - 8) as f64 * 0.1).min(0.9);
        }
        // Louder or slower than the words around it.
        let m = mid(w);
        let (lo, hi) = (by_mid.partition_point(|x| x.0 < m - NEIGHBOURHOOD - 1e-6), by_mid.partition_point(|x| x.0 <= m + NEIGHBOURHOOD + 1e-6));
        let mut near_ix: Vec<usize> = by_mid.get(lo..hi).unwrap_or_default().iter().map(|x| x.1).collect();
        near_ix.sort_unstable();
        let near: Vec<&Cand> = near_ix.iter().filter_map(|k| words.get(*k)).filter(|x| (mid(x) - m).abs() <= NEIGHBOURHOOD).collect();
        if let (Some(level), Some(med)) = (w.level, median(near.iter().filter_map(|x| x.level.map(f64::from)).collect())) {
            let over = f64::from(level) - med;
            if over >= f64::from(LOUDER_DB) {
                score[i] += 3.0 + (over - f64::from(LOUDER_DB)) * 0.2;
            }
        }
        if c.chars().count() >= 3
            && let Some(med) = median(near.iter().filter(|x| core(x.text).chars().count() >= 3).map(|x| per_char(x)).collect())
            && med > 0.0
            && per_char(w) > SLOWER * med
        {
            score[i] += 2.0;
        }
    }
    let mut order: Vec<usize> = (0..words.len()).filter(|i| score[*i] > 0.0).collect();
    order.sort_by(|a, b| score[*b].total_cmp(&score[*a]).then(a.cmp(b)));
    let mut taken: Vec<usize> = vec![];
    for i in order {
        if taken.iter().all(|t| t.abs_diff(i) >= SPACING) {
            taken.push(i);
        }
    }
    let mut out = vec![false; words.len()];
    for i in taken {
        out[i] = true;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sentence at 0.3 s per word (0.25 s long, the word's length in characters not mattering
    /// unless `slow` says so), levels all -30 dB unless `loud` raises one.
    fn sentence(text: &str, loud: Option<(usize, f32)>, slow: Option<usize>) -> Vec<(String, f64, f64, Option<f32>)> {
        let mut t = 0.0;
        text.split_whitespace()
            .enumerate()
            .map(|(i, w)| {
                let chars = core(w).chars().count().max(1) as f64;
                let len = if slow == Some(i) { chars * 0.2 } else { chars * 0.05 + 0.1 };
                let level = -30.0 + loud.filter(|l| l.0 == i).map_or(0.0, |l| l.1);
                let r = (w.to_string(), t, t + len, Some(level));
                t += len + 0.05;
                r
            })
            .collect()
    }

    fn picks(s: &[(String, f64, f64, Option<f32>)]) -> Vec<String> {
        let c: Vec<Cand> = s.iter().map(|(t, a, b, l)| Cand { text: t, start: *a, end: *b, level: *l }).collect();
        pick(&c).iter().zip(s).filter(|(p, _)| **p).map(|(_, w)| w.0.clone()).collect()
    }

    /// Hand-labelled sentences: the words a person would stress. At least four of the five match.
    #[test]
    fn the_picks_match_hand_labelled_sentences() {
        let cases: Vec<(Vec<(String, f64, f64, Option<f32>)>, &str)> = vec![
            (sentence("We sold 500 units last quarter", None, None), "500"),
            (sentence("She flew to Paris yesterday morning", None, None), "Paris"),
            (sentence("The extraordinary results surprised everyone", None, None), "extraordinary"),
            (sentence("I really did not expect that", Some((3, 9.0)), None), "not"),
            (sentence("It was a very long wait", None, Some(4)), "long"),
        ];
        let hits = cases.iter().filter(|(s, want)| picks(s) == [*want]).count();
        assert!(hits >= 4, "{:?}", cases.iter().map(|(s, w)| (picks(s), *w)).collect::<Vec<_>>());
        // These deterministic ones all match.
        assert_eq!(hits, 5);
    }

    #[test]
    fn never_more_than_one_word_in_six() {
        let s = sentence(
            "In March Paris and London signed 500 million dollar agreements covering transportation infrastructure education healthcare Amsterdam Berlin Madrid 42 percent",
            None,
            None,
        );
        let c: Vec<Cand> = s.iter().map(|(t, a, b, l)| Cand { text: t, start: *a, end: *b, level: *l }).collect();
        let p = pick(&c);
        assert!(p.iter().any(|x| *x));
        for w in p.windows(SPACING) {
            assert!(w.iter().filter(|x| **x).count() <= 1, "{p:?}");
        }
        assert!(p.iter().filter(|x| **x).count() <= p.len().div_ceil(SPACING));
        // The same words give the same picks.
        assert_eq!(p, pick(&c));
    }

    /// The neighbourhood is found by time, not by scanning every word: a long
    /// stream (an hour of talk) still finds each loud word against the words around it.
    #[test]
    fn a_long_stream_finds_its_loud_words_by_their_neighbourhood() {
        let n = 12_000;
        let c: Vec<Cand> = (0..n)
            .map(|i| {
                let t = i as f64 * 0.3;
                // The stream gets quieter over time; every 30th word is 9 dB over its neighbours.
                let level = -20.0 - i as f32 * 0.002 + if i % 30 == 15 { 9.0 } else { 0.0 };
                Cand { text: "was", start: t, end: t + 0.25, level: Some(level) }
            })
            .collect();
        let p = pick(&c);
        let picked: Vec<usize> = p.iter().enumerate().filter(|(_, x)| **x).map(|(i, _)| i).collect();
        assert_eq!(picked, (0..n).filter(|i| i % 30 == 15).collect::<Vec<_>>());
    }

    #[test]
    fn a_sentence_start_and_i_are_not_proper_nouns() {
        let s = sentence("Today I think we will win. Maybe.", None, None);
        assert!(picks(&s).is_empty(), "{:?}", picks(&s));
    }
}

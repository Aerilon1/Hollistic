//! Who is talking. Speech turns are cut from a transcript's words ([`turns`]), the
//! worker embeds each turn's audio (`speakerEmbed`), and [`cluster`] groups the embeddings into
//! speakers: average-linkage agglomerative clustering on cosine similarity. Pure and
//! deterministic: the same embeddings give the same speakers, numbered by first appearance.

use std::ops::Range;

use crate::segment::sentence_end;

/// A pause this long (seconds) between two words ends a turn.
pub const TURN_PAUSE: f64 = 0.3;
/// A turn shorter than this is embedded together with its neighbour.
pub const TURN_MIN: f64 = 1.5;
/// A turn longer than this is cut at its longest pause.
pub const TURN_MAX: f64 = 10.0;

/// Clusters merge while their best pair is at least this similar: above ECAPA's "different voices"
/// range (about -0.1-0.4; the two fixture readers score at most 0.18 across) and under what one
/// voice scores on short turns (the fixture reader's 3 s turns score 0.53-1.0 among themselves: the
/// plan's 0.55 split that reader in two).
pub const MERGE_SIMILARITY: f32 = 0.45;
/// The most speakers Find Speakers makes.
pub const MAX_SPEAKERS: usize = 8;
/// A speaker with less speech than this (seconds) is merged into the nearest one: a handful of
/// words is too little to tell a voice from noise in the embeddings. only into one
/// with at least this much speech, or one at least [`SHORT_MERGE_SIMILARITY`] alike: two short
/// voices nothing alike (dialogue-scene's four 2.7 s lines, two voices) stay two speakers.
pub const MIN_SPEECH: f64 = 3.0;
/// A speaker with under [`MIN_SPEECH`] joins another short one only when they are
/// at least this alike (one voice's short turns score 0.3-0.7 among themselves, two voices'
/// mostly under it).
pub const SHORT_MERGE_SIMILARITY: f32 = 0.3;

/// Pauses within this many seconds of the longest count as equally long when a turn is cut.
const TIE: f64 = 0.02;

/// One speech turn of a word stream.
#[derive(Clone, Debug, PartialEq)]
pub struct Turn {
    /// Its words (indices into the stream given to [`turns`]).
    pub words: Range<usize>,
    /// The seconds its words span: from the first word's start to the last word's end.
    pub span: (f64, f64),
    /// The audio to embed: [`Turn::span`], widened over a neighbour when the turn is shorter
    /// than [`TURN_MIN`] (the turn keeps its own words).
    pub embed: (f64, f64),
}

impl Turn {
    /// Seconds of speech in its own span.
    pub fn seconds(&self) -> f64 {
        (self.span.1 - self.span.0).max(0.0)
    }
}

/// The speech turns of `words` (`(start, end, text)` in seconds, time-ordered): a turn ends at a
/// pause of at least [`TURN_PAUSE`] or after a sentence end, and a turn longer than [`TURN_MAX`]
/// is cut at its longest pauses. Turns shorter than [`TURN_MIN`] are embedded with a neighbour
/// (the closer one) but keep their own words.
pub fn turns(words: &[(f64, f64, &str)]) -> Vec<Turn> {
    let gap = |i: usize| match (words.get(i), words.get(i + 1)) {
        (Some(a), Some(b)) => b.0 - a.1,
        _ => f64::INFINITY,
    };
    let mut runs: Vec<Range<usize>> = vec![];
    let mut from = 0;
    for i in 0..words.len() {
        if gap(i) >= TURN_PAUSE || words.get(i).is_some_and(|w| sentence_end(w.2)) {
            runs.push(from..i + 1);
            from = i + 1;
        }
    }
    let mut cut: Vec<Range<usize>> = vec![];
    for r in runs {
        split_long(words, r, &mut cut);
    }
    let own: Vec<(f64, f64)> =
        cut.iter().map(|r| (words.get(r.start).map_or(0.0, |w| w.0), r.end.checked_sub(1).and_then(|e| words.get(e)).map_or(0.0, |w| w.1))).collect();
    cut.iter()
        .enumerate()
        .map(|(k, r)| {
            let span = own.get(k).copied().unwrap_or_default();
            Turn { words: r.clone(), span, embed: widened(&own, k) }
        })
        .collect()
}

/// `r` cut at its longest pause until every part fits [`TURN_MAX`] (or is a single word); the cut
/// leaves both sides at least [`TURN_MIN`] long when any pause allows it, and among pauses of
/// about the same length takes the one nearest the middle.
fn split_long(words: &[(f64, f64, &str)], r: Range<usize>, out: &mut Vec<Range<usize>>) {
    let (Some(first), Some(last)) = (words.get(r.start), r.end.checked_sub(1).and_then(|e| words.get(e))) else { return };
    if last.1 - first.0 <= TURN_MAX || r.len() < 2 {
        out.push(r);
        return;
    }
    let mid = (first.0 + last.1) / 2.0;
    let gaps: Vec<(usize, f64, f64)> = (r.start..r.end - 1)
        .filter_map(|i| {
            let (a, b) = (words.get(i)?, words.get(i + 1)?);
            Some((i, b.0 - a.1, (b.0 - mid).abs()))
        })
        .collect();
    let sides_ok = |i: usize| words.get(i).is_some_and(|w| w.1 - first.0 >= TURN_MIN) && words.get(i + 1).is_some_and(|w| last.1 - w.0 >= TURN_MIN);
    let pick = |ok: &dyn Fn(usize) -> bool| -> Option<usize> {
        let longest = gaps.iter().filter(|g| ok(g.0)).map(|g| g.1).fold(f64::NEG_INFINITY, f64::max);
        gaps.iter()
            .filter(|g| ok(g.0) && g.1 >= longest - TIE)
            .fold(None, |b: Option<&(usize, f64, f64)>, g| if b.is_none_or(|b| g.2 < b.2) { Some(g) } else { b })
            .map(|g| g.0)
    };
    let Some(i) = pick(&sides_ok).or_else(|| pick(&|_| true)) else {
        out.push(r);
        return;
    };
    split_long(words, r.start..i + 1, out);
    split_long(words, i + 1..r.end, out);
}

/// The audio span turn `k` of `own` (the turns' own spans) is embedded from.
fn widened(own: &[(f64, f64)], k: usize) -> (f64, f64) {
    let Some(&(mut a, mut b)) = own.get(k) else { return (0.0, 0.0) };
    if b - a >= TURN_MIN {
        return (a, b);
    }
    // The closer neighbour first (the next one on a tie), then on in that direction while the
    // span is still short.
    let before = k.checked_sub(1).and_then(|p| own.get(p)).map(|p| a - p.1);
    let after = own.get(k + 1).map(|n| n.0 - b);
    let forwards = match (before, after) {
        (Some(p), Some(n)) => n <= p,
        (None, Some(_)) => true,
        _ => false,
    };
    let mut at = k;
    for _ in 0..3 {
        if b - a >= TURN_MIN {
            break;
        }
        let next = if forwards { at.checked_add(1) } else { at.checked_sub(1) };
        let Some(n) = next else { break };
        let Some(&(x, y)) = own.get(n) else { break };
        (a, b) = (a.min(x), b.max(y));
        at = n;
    }
    (a, b)
}

/// One turn's voice for [`cluster`].
#[derive(Clone, Copy, Debug)]
pub struct Voice<'a> {
    /// Its embedding (any length; compared by cosine).
    pub embedding: &'a [f32],
    /// Seconds of speech it stands for.
    pub seconds: f64,
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (f64::from(*x), f64::from(*y));
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    let den = (aa * bb).sqrt();
    if den > 0.0 { (ab / den) as f32 } else { 0.0 }
}

/// Group `voices` into speakers, in the order given. Average-linkage agglomerative clustering on
/// cosine similarity: the two clusters with the highest average similarity merge while that is at
/// least [`MERGE_SIMILARITY`] or more than `max` clusters remain (`max` is at least 1); then a
/// cluster with under [`MIN_SPEECH`] seconds of speech joins the most similar cluster that has
/// that much speech or is at least [`SHORT_MERGE_SIMILARITY`] alike, the least speech first (with
/// none such, it stays a speaker). Returns each voice's speaker, `0..`, numbered by first appearance. Deterministic: ties
/// go to the lower index.
pub fn cluster(voices: &[Voice], max: usize) -> Vec<usize> {
    let n = voices.len();
    if n == 0 {
        return vec![];
    }
    let max = max.max(1);
    // Average linkage over the members (UPGMA): the similarity of a merged cluster to another is
    // the size-weighted mean of its parts'.
    let mut sim = vec![0f32; n * n];
    for i in 0..n {
        for j in i + 1..n {
            let s = match (voices.get(i), voices.get(j)) {
                (Some(a), Some(b)) => cosine(a.embedding, b.embedding),
                _ => 0.0,
            };
            if let Some(x) = sim.get_mut(i * n + j) {
                *x = s;
            }
            if let Some(x) = sim.get_mut(j * n + i) {
                *x = s;
            }
        }
    }
    let mut c = Clusters {
        n,
        sim,
        size: vec![1.0; n],
        seconds: voices.iter().map(|v| v.seconds).collect(),
        alive: vec![true; n],
        parent: (0..n).collect(),
        best: vec![None; n],
        count: n,
    };
    for i in 0..n {
        c.refresh(i);
    }
    while c.count > 1 {
        let Some((i, j, s)) = c.closest() else { break };
        if s < MERGE_SIMILARITY && c.count <= max {
            break;
        }
        c.merge(i, j);
    }
    // Short clusters no cluster could take (they stay speakers).
    let mut kept = vec![false; n];
    while c.count > 1 {
        // The cluster with the least speech under the minimum (the lowest index of equals).
        let small = (0..n).filter(|&i| c.is_alive(i) && c.seconds_of(i) < MIN_SPEECH && !kept.get(i).copied().unwrap_or(true)).fold(
            None,
            |b: Option<usize>, i| match b {
                Some(b) if c.seconds_of(b) <= c.seconds_of(i) => Some(b),
                _ => Some(i),
            },
        );
        let Some(i) = small else { break };
        // Into the most similar cluster with enough speech, or alike enough.
        let mut to: Option<(f32, usize)> = None;
        for j in (0..n).filter(|&j| j != i && c.is_alive(j)) {
            let s = c.s(i, j);
            if (c.seconds_of(j) >= MIN_SPEECH || s >= SHORT_MERGE_SIMILARITY) && to.is_none_or(|b| s > b.0) {
                to = Some((s, j));
            }
        }
        let Some((_, j)) = to else {
            if let Some(k) = kept.get_mut(i) {
                *k = true;
            }
            continue;
        };
        c.merge(i.min(j), i.max(j));
        // The merged cluster is looked at again, and so is every kept one: the merge may have made
        // a cluster with enough speech to take it.
        kept.fill(false);
    }
    // Numbered by first appearance.
    let mut order: Vec<usize> = vec![];
    (0..n)
        .map(|i| {
            let r = c.root(i);
            match order.iter().position(|o| *o == r) {
                Some(p) => p,
                None => {
                    order.push(r);
                    order.len() - 1
                }
            }
        })
        .collect()
}

struct Clusters {
    n: usize,
    sim: Vec<f32>,
    size: Vec<f32>,
    seconds: Vec<f64>,
    alive: Vec<bool>,
    parent: Vec<usize>,
    /// For each live cluster: its most similar other live cluster (the lowest index of equals).
    best: Vec<Option<(f32, usize)>>,
    count: usize,
}

impl Clusters {
    fn s(&self, i: usize, j: usize) -> f32 {
        self.sim.get(i * self.n + j).copied().unwrap_or(0.0)
    }

    fn is_alive(&self, i: usize) -> bool {
        self.alive.get(i).copied().unwrap_or(false)
    }

    fn seconds_of(&self, i: usize) -> f64 {
        self.seconds.get(i).copied().unwrap_or(0.0)
    }

    fn root(&self, mut i: usize) -> usize {
        while let Some(&p) = self.parent.get(i).filter(|p| **p != i) {
            i = p;
        }
        i
    }

    /// Recompute `i`'s most similar partner.
    fn refresh(&mut self, i: usize) {
        let mut best: Option<(f32, usize)> = None;
        for j in (0..self.n).filter(|&j| j != i && self.alive.get(j).copied().unwrap_or(false)) {
            let s = self.s(i, j);
            if best.is_none_or(|b| s > b.0) {
                best = Some((s, j));
            }
        }
        if let Some(b) = self.best.get_mut(i) {
            *b = best;
        }
    }

    /// The most similar pair `(i, j, similarity)`, `i < j`, the lowest indices of equals.
    fn closest(&self) -> Option<(usize, usize, f32)> {
        let mut out: Option<(usize, usize, f32)> = None;
        for i in (0..self.n).filter(|&i| self.is_alive(i)) {
            let Some((s, j)) = self.best.get(i).copied().flatten() else { continue };
            if out.is_none_or(|o| s > o.2) {
                out = Some((i.min(j), i.max(j), s));
            }
        }
        out
    }

    /// Merge cluster `j` into `i` (`i < j`).
    fn merge(&mut self, i: usize, j: usize) {
        let (si, sj) = (self.size.get(i).copied().unwrap_or(1.0), self.size.get(j).copied().unwrap_or(1.0));
        let others: Vec<usize> = (0..self.n).filter(|&k| k != i && k != j && self.is_alive(k)).collect();
        for k in others {
            let s = (si * self.s(i, k) + sj * self.s(j, k)) / (si + sj);
            if let Some(x) = self.sim.get_mut(i * self.n + k) {
                *x = s;
            }
            if let Some(x) = self.sim.get_mut(k * self.n + i) {
                *x = s;
            }
        }
        let extra = self.seconds_of(j);
        if let Some(x) = self.size.get_mut(i) {
            *x = si + sj;
        }
        if let Some(x) = self.seconds.get_mut(i) {
            *x += extra;
        }
        if let Some(x) = self.alive.get_mut(j) {
            *x = false;
        }
        if let Some(x) = self.parent.get_mut(j) {
            *x = i;
        }
        if let Some(x) = self.best.get_mut(j) {
            *x = None;
        }
        self.count -= 1;
        // A merged similarity never exceeds the larger of its parts: only the rows that pointed at
        // `i` or `j`, and `i`'s own, can have a new best.
        self.refresh(i);
        let rows: Vec<usize> = (0..self.n).filter(|&k| k != i && self.is_alive(k)).collect();
        for k in rows {
            if self.best.get(k).copied().flatten().is_some_and(|b| b.1 == i || b.1 == j) {
                self.refresh(k);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator (xorshift): the tests' noise.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32
        }
    }

    /// A 192-d embedding around voice `group`'s axis: its own axis 1, noise `noise` on all.
    fn embed(group: usize, noise: f32, rng: &mut Rng) -> Vec<f32> {
        (0..192).map(|d| if d == group { 1.0 } else { 0.0 } + noise * rng.next()).collect()
    }

    fn voices(embeddings: &[Vec<f32>], seconds: f64) -> Vec<Voice<'_>> {
        embeddings.iter().map(|e| Voice { embedding: e, seconds }).collect()
    }

    #[test]
    fn three_well_separated_groups_are_three_speakers() {
        let mut rng = Rng(7);
        // Turns alternate A B C A B C …; noise 0.05 per dimension.
        let e: Vec<Vec<f32>> = (0..30).map(|i| embed(i % 3, 0.05, &mut rng)).collect();
        let labels = cluster(&voices(&e, 4.0), MAX_SPEAKERS);
        assert_eq!(labels.len(), 30);
        // Numbered by first appearance: A=0, B=1, C=2, and every turn with its group.
        for (i, l) in labels.iter().enumerate() {
            assert_eq!(*l, i % 3, "turn {i}");
        }
    }

    #[test]
    fn one_voice_with_noise_is_one_speaker() {
        let mut rng = Rng(11);
        // Noise 0.08 on 192 dimensions: pairs of the same voice still score about 0.6-0.9.
        let e: Vec<Vec<f32>> = (0..40).map(|_| embed(5, 0.08, &mut rng)).collect();
        let labels = cluster(&voices(&e, 3.5), MAX_SPEAKERS);
        assert!(labels.iter().all(|l| *l == 0), "{labels:?}");
    }

    /// The fixtures' reader scored 0.53-1.0 between her 3 s turns, and the plan's 0.55 made two
    /// speakers of her: turns of one voice that agree at about 0.5 stay one speaker, and a second
    /// voice at 0.0-0.2 from them is still another.
    #[test]
    fn short_turns_of_one_voice_that_agree_at_half_are_one_speaker() {
        let mut rng = Rng(17);
        let mut e: Vec<Vec<f32>> = (0..8).map(|_| embed(5, 0.125, &mut rng)).collect();
        let pair = cosine(&e[0], &e[1]);
        assert!((0.3..0.7).contains(&pair), "the fixture's range: {pair}");
        let one = cluster(&voices(&e, 3.0), MAX_SPEAKERS);
        assert!(one.iter().all(|l| *l == 0), "{one:?}");
        e.extend((0..8).map(|_| embed(9, 0.125, &mut rng)));
        let two = cluster(&voices(&e, 3.0), MAX_SPEAKERS);
        assert_eq!(two, [vec![0; 8], vec![1; 8]].concat());
    }

    #[test]
    fn twelve_groups_are_capped_at_eight_speakers() {
        let mut rng = Rng(3);
        let e: Vec<Vec<f32>> = (0..60).map(|i| embed(i % 12, 0.03, &mut rng)).collect();
        let labels = cluster(&voices(&e, 5.0), MAX_SPEAKERS);
        let mut used: Vec<usize> = labels.clone();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used, (0..8).collect::<Vec<_>>());
        // A smaller cap is respected too, and 1 puts everyone together.
        assert_eq!(cluster(&voices(&e, 5.0), 3).iter().max(), Some(&2));
        assert!(cluster(&voices(&e, 5.0), 1).iter().all(|l| *l == 0));
    }

    #[test]
    fn the_same_input_gives_the_same_speakers() {
        let mut rng = Rng(99);
        let e: Vec<Vec<f32>> = (0..50).map(|i| embed((i * 7) % 5, 0.4, &mut rng)).collect();
        let a = cluster(&voices(&e, 3.0), MAX_SPEAKERS);
        let b = cluster(&voices(&e, 3.0), MAX_SPEAKERS);
        assert_eq!(a, b);
        // Identical embeddings tie everywhere: still one speaker.
        let same = vec![vec![1.0f32, 0.0]; 5];
        assert_eq!(cluster(&voices(&same, 3.0), 8), vec![0; 5]);
    }

    #[test]
    fn a_speaker_with_little_speech_joins_the_nearest() {
        let mut rng = Rng(5);
        // Voices A and B speak a lot; C says one 1 s word, nothing like either.
        let mut e: Vec<Vec<f32>> = (0..10).map(|i| embed(i % 2, 0.03, &mut rng)).collect();
        e.push(embed(2, 0.03, &mut rng));
        let mut v = voices(&e, 5.0);
        v[10].seconds = 1.0;
        let labels = cluster(&v, MAX_SPEAKERS);
        assert_eq!(labels.iter().max(), Some(&1), "{labels:?}");
        // With 3 s of speech it is a speaker of its own.
        v[10].seconds = 3.0;
        assert_eq!(cluster(&v, MAX_SPEAKERS).iter().max(), Some(&2));
        // Nothing but short speech: voices nothing alike stay apart (A, B and C);
        // nothing at all is nothing.
        assert_eq!(cluster(&voices(&e, 0.5), MAX_SPEAKERS).iter().max(), Some(&2));
        assert!(cluster(&[], MAX_SPEAKERS).is_empty());
        assert_eq!(cluster(&voices(&e[..1], 0.1), MAX_SPEAKERS), vec![0]);
    }

    /// dialogue-scene's four short lines (two voices, about 2.7 s of words each)
    /// gave one speaker while the voices were far apart: two short voices stay two; a 1 s noise
    /// cluster next to a 10 s voice still joins it; short turns of one voice still come together.
    #[test]
    fn two_short_voices_stay_two_speakers() {
        let mut rng = Rng(23);
        // Two takes per voice, 1 s each: 2 s of speech per voice, about 0.6 more alike within one.
        let e: Vec<Vec<f32>> = (0..4).map(|i| embed(i % 2, 0.03, &mut rng)).collect();
        assert!(cosine(&e[0], &e[2]) - cosine(&e[0], &e[1]) > 0.6);
        assert_eq!(cluster(&voices(&e, 1.0), MAX_SPEAKERS), [0, 1, 0, 1]);
        // A 1 s noise cluster next to a 10 s voice joins it.
        let mut e: Vec<Vec<f32>> = (0..5).map(|_| embed(0, 0.03, &mut rng)).collect();
        e.push(embed(7, 0.03, &mut rng));
        let mut v = voices(&e, 2.0);
        v[5].seconds = 1.0;
        assert_eq!(cluster(&v, MAX_SPEAKERS), vec![0; 6]);
        // One voice's short turns agreeing at about half: one speaker, short as they are.
        let e: Vec<Vec<f32>> = (0..4).map(|_| embed(5, 0.125, &mut rng)).collect();
        assert!(cluster(&voices(&e, 0.6), MAX_SPEAKERS).iter().all(|l| *l == 0));
    }

    #[test]
    fn a_long_input_clusters_quickly() {
        let mut rng = Rng(21);
        let e: Vec<Vec<f32>> = (0..1500).map(|i| embed((i / 3) % 4, 0.05, &mut rng)).collect();
        let t = std::time::Instant::now();
        let labels = cluster(&voices(&e, 4.0), MAX_SPEAKERS);
        assert_eq!(labels.iter().max(), Some(&3));
        assert!(t.elapsed().as_secs_f64() < 5.0, "{:?}", t.elapsed());
    }

    #[test]
    fn turns_split_at_pauses_and_sentence_ends() {
        // A pause after "friend"; "today." ends a sentence, "Fine." another with no pause after it.
        let w = [
            (0.0, 0.5, "Hello"),
            (0.5, 1.0, "there"),
            (1.0, 1.5, "my"),
            (1.5, 2.0, "friend"),
            (2.6, 3.0, "How"),
            (3.0, 3.4, "are"),
            (3.4, 3.8, "you"),
            (3.8, 4.6, "today."),
            (4.7, 5.5, "Fine."),
            (5.5, 6.5, "Thanks."),
        ];
        let t = turns(&w);
        assert_eq!(t.iter().map(|t| t.words.clone()).collect::<Vec<_>>(), vec![0..4, 4..8, 8..9, 9..10]);
        assert_eq!(t[0].span, (0.0, 2.0));
        // The long ones are embedded as they are; the two short ones together (each other's
        // neighbour: 1.8 s).
        assert_eq!(t[1].embed, (2.6, 4.6));
        assert_eq!(t[2].embed, (4.7, 6.5));
        assert_eq!(t[3].embed, (4.7, 6.5));
        assert_eq!(t[3].span, (5.5, 6.5));
    }

    #[test]
    fn short_turns_are_embedded_with_the_closer_neighbour_but_keep_their_words() {
        let w = [(0.0, 2.0, "stretch"), (2.5, 2.9, "Yes."), (4.0, 7.0, "answer")];
        let t = turns(&w);
        assert_eq!(t.iter().map(|t| t.words.clone()).collect::<Vec<_>>(), vec![0..1, 1..2, 2..3]);
        // "Yes." is 0.4 s long; the first turn is 0.5 s away, the next 1.1 s: it joins the first.
        assert_eq!(t[1].span, (2.5, 2.9));
        assert_eq!(t[1].embed, (0.0, 2.9));
        assert_eq!(t[0].embed, t[0].span);
        assert_eq!(t[2].embed, t[2].span);
        // A lone short word has no neighbour to join.
        assert_eq!(turns(&[(1.0, 1.4, "Hm.")])[0].embed, (1.0, 1.4));
    }

    #[test]
    fn a_long_turn_is_cut_at_its_longest_pause() {
        // 16 s of words with pauses under the turn pause: 0.25 s after word 15 and 0.1 s after word 9.
        let mut w: Vec<(f64, f64, &str)> = vec![];
        let mut t = 0.0;
        for i in 0..32 {
            w.push((t, t + 0.5, "word"));
            t += 0.5
                + if i == 15 {
                    0.25
                } else if i == 9 {
                    0.1
                } else {
                    0.0
                };
        }
        let r = turns(&w);
        assert_eq!(r.iter().map(|t| t.words.clone()).collect::<Vec<_>>(), vec![0..16, 16..32]);
        assert!(r.iter().all(|t| t.seconds() <= TURN_MAX));
        // No pauses at all: cut near the middle, no word lost.
        let flat: Vec<(f64, f64, &str)> = (0..40).map(|i| (i as f64 * 0.5, i as f64 * 0.5 + 0.5, "w")).collect();
        let r = turns(&flat);
        assert_eq!(r.iter().map(|t| t.words.len()).collect::<Vec<_>>(), vec![20, 20]);
        assert!(turns(&[]).is_empty());
    }
}

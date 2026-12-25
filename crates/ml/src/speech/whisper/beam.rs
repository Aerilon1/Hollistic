//! Beam search, the "Accurate" recognition (greedy stays "Fast").
//!
//! The reference's `BeamSearchDecoder` with faster-whisper's settings: beam 5, patience 1. Each
//! window keeps its 5 likeliest hypotheses; per step every hypothesis offers its 6 best next
//! tokens (the same logit rules as greedy: suppress lists, timestamp rules, [`Rules::mask_rows`]),
//! the candidates are ranked by their summed log-probability and the best 5 that don't end the
//! text go on, while those that end it (above the fifth) are kept as finished. A window is done
//! once `round(beam × patience)` hypotheses have finished (or none can go on); at the sample
//! length its live hypotheses count as finished too. The result is the finished hypothesis with
//! the best log-probability per token (faster-whisper's length penalty 1: the sum over the
//! tokens without the end of text).
//!
//! The beams are rows of the batched decoder: a window's beams are consecutive rows that
//! share its cross-attention keys and values ([`super::model::TextDecoder::forward_rows`]), and
//! after each step the self-attention cache is reordered to the surviving hypotheses
//! ([`BatchCache::reorder`]). The first step runs one row per window (every beam's prompt is the
//! same). Only the `k` best tokens of each row come back to the host ([`Rules::top_rows`]).
//! The search itself ([`search`]) only sees a [`Scorer`], so it is tested without a model.

use candle_core::Tensor;

use crate::engine::{Job, JobError};

use super::decode::Row;
use super::model::{BatchCache, CrossKvBatch, Whisper};
use super::rules::Rules;

/// The beam width of Accurate.
pub const BEAM_SIZE: usize = 5;
/// A step ends a window once `patience × beam` hypotheses have finished.
pub const PATIENCE: f64 = 1.0;

/// How wide to search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamOptions {
    pub beam: usize,
    pub patience: f64,
}

impl Default for BeamOptions {
    fn default() -> Self {
        BeamOptions { beam: BEAM_SIZE, patience: PATIENCE }
    }
}

impl BeamOptions {
    /// How many finished hypotheses end a window.
    pub fn max_candidates(&self) -> usize {
        ((self.beam.max(1) as f64 * self.patience).round() as usize).max(1)
    }
}

/// What one step of the decoder gives: each row's best tokens (token, log-probability; best
/// first) and, on the first step, each row's no-speech probability.
pub struct Step {
    pub candidates: Vec<Vec<(u32, f64)>>,
    pub no_speech: Option<Vec<f64>>,
}

/// The next-token scores of a batch of rows.
pub trait Scorer {
    /// Feed `tokens` (one per row; the first step: the prompt for each row) to the rows. Before
    /// that, `from` (absent on the first step) reorders the rows: row `r` continues what old row
    /// `from[r]` held. `histories[r]` are row `r`'s tokens after the prompt (the rules read
    /// them); `k` tokens per row are asked for.
    fn step(&mut self, from: Option<&[usize]>, tokens: &[u32], histories: &[&[u32]], k: usize) -> Result<Step, JobError>;
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Hyp {
    tokens: Vec<u32>,
    logprobs: Vec<f64>,
    sum: f64,
    /// The row of the last step that holds this hypothesis less its last token.
    parent: usize,
}

impl Hyp {
    /// The log-probability per token the result is ranked by.
    fn score(&self) -> f64 {
        self.sum / self.tokens.len().max(1) as f64
    }
}

#[derive(Default)]
struct Window {
    live: Vec<Hyp>,
    finished: Vec<Hyp>,
    done: bool,
}

/// Beam search over `windows` windows whose prompt is `prompt`: one [`Row`] per window (its
/// tokens without the end of text; `sum_logprob` includes the end of text's when it has one).
pub fn search(scorer: &mut dyn Scorer, windows: usize, prompt: &[u32], eot: u32, sample_len: usize, o: BeamOptions) -> Result<Vec<Row>, JobError> {
    if windows == 0 {
        return Ok(Vec::new());
    }
    let beam = o.beam.max(1);
    let max_candidates = o.max_candidates();
    let mut state: Vec<Window> = (0..windows).map(|_| Window { live: vec![Hyp::default()], ..Window::default() }).collect();
    let mut no_speech = vec![0.0; windows];
    // The rows of the last step: (window, its hypothesis) per row.
    let mut rows: Vec<(usize, usize)> = (0..windows).map(|w| (w, 0)).collect();
    let mut from: Option<Vec<usize>> = None;
    let mut input: Vec<u32> = prompt.iter().copied().cycle().take(prompt.len() * windows).collect();
    loop {
        let histories: Vec<&[u32]> = rows.iter().map(|(w, h)| state.get(*w).and_then(|s| s.live.get(*h)).map_or(&[][..], |x| x.tokens.as_slice())).collect();
        let step = scorer.step(from.as_deref(), &input, &histories, beam + 1)?;
        if let Some(ns) = &step.no_speech {
            for ((w, _), p) in rows.iter().zip(ns) {
                if let Some(x) = no_speech.get_mut(*w) {
                    *x = *p;
                }
            }
        }
        // Each window's candidates, from its rows.
        for (w, s) in state.iter_mut().enumerate() {
            if s.done {
                continue;
            }
            let mut cands: Vec<(f64, usize, u32, f64, usize)> = Vec::new();
            for (r, (rw, h)) in rows.iter().enumerate() {
                if *rw != w {
                    continue;
                }
                let Some(hyp) = s.live.get(*h) else { continue };
                // A padding row repeats a hypothesis: it offers nothing new.
                if rows.iter().take(r).any(|x| x == &(*rw, *h)) {
                    continue;
                }
                for (t, lp) in step.candidates.get(r).into_iter().flatten().take(beam + 1) {
                    if lp.is_finite() {
                        cands.push((hyp.sum + lp, *h, *t, *lp, r));
                    }
                }
            }
            // Best first; ties keep the order they came in (stable).
            cands.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut live = Vec::with_capacity(beam);
            let mut finished = Vec::new();
            for (sum, h, t, lp, r) in cands {
                let Some(prev) = s.live.get(h) else { continue };
                if t == eot {
                    finished.push(Hyp { tokens: prev.tokens.clone(), logprobs: prev.logprobs.clone(), sum, parent: r });
                } else {
                    let mut n = prev.clone();
                    n.tokens.push(t);
                    n.logprobs.push(lp);
                    n.sum = sum;
                    n.parent = r;
                    live.push(n);
                    if live.len() == beam {
                        break;
                    }
                }
            }
            for f in finished {
                if s.finished.len() >= max_candidates {
                    break;
                }
                s.finished.push(f);
            }
            s.live = live;
            if s.finished.len() >= max_candidates || s.live.is_empty() || s.live.iter().any(|h| h.tokens.len() >= sample_len) {
                s.done = true;
            }
        }
        if state.iter().all(|s| s.done) {
            break;
        }
        // The next step's rows: every window `beam` rows (its live hypotheses, the first repeated
        // to fill; a done window repeats its first row and feeds the end of text).
        let mut next_rows = Vec::with_capacity(windows * beam);
        let mut next_from = Vec::with_capacity(windows * beam);
        let mut next_input = Vec::with_capacity(windows * beam);
        for (w, s) in state.iter().enumerate() {
            let first_row = rows.iter().position(|(rw, _)| *rw == w).unwrap_or(0);
            for j in 0..beam {
                let h = if s.done || s.live.is_empty() { 0 } else { j.min(s.live.len() - 1) };
                let hyp = if s.done { None } else { s.live.get(h) };
                next_from.push(hyp.map_or(first_row, |x| x.parent));
                next_input.push(hyp.and_then(|x| x.tokens.last().copied()).unwrap_or(eot));
                next_rows.push((w, if s.done { usize::MAX } else { h }));
            }
        }
        rows = next_rows;
        from = Some(next_from);
        input = next_input;
    }
    Ok(state
        .into_iter()
        .zip(no_speech)
        .map(|(mut s, ns)| {
            if s.finished.len() < beam {
                let mut live = std::mem::take(&mut s.live);
                live.sort_by(|a, b| b.sum.total_cmp(&a.sum));
                let room = beam - s.finished.len();
                s.finished.extend(live.into_iter().take(room));
            }
            let best = s.finished.into_iter().fold(None::<Hyp>, |best, h| match best {
                Some(b) if b.score() >= h.score() => Some(b),
                _ => Some(h),
            });
            let h = best.unwrap_or_default();
            Row { tokens: h.tokens, token_logprobs: h.logprobs, sum_logprob: h.sum, no_speech_prob: ns }
        })
        .collect())
}

/// The decoder as a [`Scorer`]: `cross` holds the windows, the rows are their beams.
pub struct ModelScorer<'a> {
    pub model: &'a Whisper,
    pub cross: &'a CrossKvBatch,
    pub rules: &'a Rules,
    pub sot_index: usize,
    pub no_speech: u32,
    pub job: &'a Job,
    cache: BatchCache,
    first: bool,
}

impl<'a> ModelScorer<'a> {
    pub fn new(model: &'a Whisper, cross: &'a CrossKvBatch, rules: &'a Rules, sot_index: usize, no_speech: u32, job: &'a Job) -> ModelScorer<'a> {
        ModelScorer { model, cross, rules, sot_index, no_speech, job, cache: BatchCache::default(), first: true }
    }
}

impl Scorer for ModelScorer<'_> {
    fn step(&mut self, from: Option<&[usize]>, tokens: &[u32], histories: &[&[u32]], k: usize) -> Result<Step, JobError> {
        self.job.check()?;
        if let Some(f) = from {
            self.cache.reorder(f)?;
        }
        let b = histories.len();
        let n = tokens.len() / b.max(1);
        let hidden = self.model.decoder.forward_rows(tokens, b, self.cross, &mut self.cache)?;
        let d = hidden.dim(1)?;
        let hidden = hidden.reshape((b, n, d))?;
        let logits = self.model.decoder.logits(&hidden.narrow(1, n - 1, 1)?.squeeze(1)?.contiguous()?)?;
        let at_sot: Option<Tensor> =
            if self.first { Some(self.model.decoder.logits(&hidden.narrow(1, self.sot_index, 1)?.squeeze(1)?.contiguous()?)?) } else { None };
        self.first = false;
        let ruled = self.rules.mask_rows(&logits, histories)?;
        let (candidates, no_speech) = self.rules.top_rows(&ruled, k, at_sot.as_ref().map(|t| (t, self.no_speech)))?;
        Ok(Step { candidates, no_speech })
    }
}

/// Beam search of every window of `cross` with the same prompt (the batched
/// greedy's counterpart, [`super::decode::greedy_batch`]).
#[allow(clippy::too_many_arguments)]
pub fn search_batch(
    model: &Whisper,
    cross: &CrossKvBatch,
    prompt: &[u32],
    sot_index: usize,
    rules: &Rules,
    no_speech: u32,
    o: BeamOptions,
    job: &Job,
) -> Result<Vec<Row>, JobError> {
    let text_ctx = model.dims.text_ctx;
    let sample_len = (text_ctx / 2).min(text_ctx.saturating_sub(prompt.len()));
    let mut scorer = ModelScorer::new(model, cross, rules, sot_index, no_speech, job);
    search(&mut scorer, cross.rows(), prompt, rules.tokens.eot, sample_len, o)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    const EOT: u32 = 9;

    type Table = Vec<(Vec<u32>, Vec<(u32, f64)>)>;

    /// Next-token probabilities by window and history (anything else: the end of text,
    /// certain). It checks that every row continues the row `from` names: its history less the
    /// token it is fed.
    struct Scripted {
        /// One table per window (the last one for windows past the end).
        tables: Vec<Table>,
        beam: usize,
        last: Vec<Vec<u32>>,
        steps: usize,
    }

    fn table_of(t: &[(&[u32], &[(u32, f64)])]) -> Table {
        t.iter().map(|(h, c)| (h.to_vec(), c.iter().map(|(t, p)| (*t, p.ln())).collect())).collect()
    }

    impl Scripted {
        fn new(tables: Vec<Table>, beam: usize) -> Scripted {
            Scripted { tables, beam, last: Vec::new(), steps: 0 }
        }
    }

    impl Scorer for Scripted {
        fn step(&mut self, from: Option<&[usize]>, tokens: &[u32], histories: &[&[u32]], k: usize) -> Result<Step, JobError> {
            if let Some(f) = from {
                assert_eq!(f.len(), histories.len());
                assert_eq!(tokens.len(), histories.len(), "one token per row after the prompt");
                for (r, h) in histories.iter().enumerate() {
                    if h.is_empty() {
                        continue; // a done window's row
                    }
                    assert_eq!(h.last(), tokens.get(r), "row {r} is fed its last token");
                    assert_eq!(&h[..h.len() - 1], self.last[f[r]].as_slice(), "row {r} continues row {}", f[r]);
                }
            }
            self.last = histories.iter().map(|h| h.to_vec()).collect();
            self.steps += 1;
            let candidates = histories
                .iter()
                .enumerate()
                .map(|(r, h)| {
                    let w = if from.is_none() { r } else { r / self.beam };
                    let table = self.tables.get(w).or(self.tables.last()).unwrap();
                    let mut c = table.iter().find(|(t, _)| t.as_slice() == *h).map_or_else(|| vec![(EOT, 0.0)], |(_, c)| c.clone());
                    c.sort_by(|a, b| b.1.total_cmp(&a.1));
                    c.truncate(k);
                    c
                })
                .collect();
            Ok(Step { candidates, no_speech: from.is_none().then(|| vec![0.25; histories.len()]) })
        }
    }

    /// Greedy takes the likelier first token and then has to settle; the beam keeps the second
    /// one, whose continuation is far likelier, and ends with the better sequence per token.
    fn table() -> Table {
        table_of(&[(&[], &[(1, 0.6), (2, 0.4)]), (&[1], &[(3, 0.35), (4, 0.33), (EOT, 0.32)]), (&[2], &[(3, 0.95), (EOT, 0.05)])])
    }

    #[test]
    fn the_beam_finds_the_likelier_sequence_greedy_misses() {
        let greedy = search(&mut Scripted::new(vec![table()], 1), 1, &[100, 101], EOT, 50, BeamOptions { beam: 1, patience: 1.0 }).unwrap();
        assert_eq!(greedy[0].tokens, vec![1, 3]);
        let mut s = Scripted::new(vec![table()], BEAM_SIZE);
        let beam = search(&mut s, 1, &[100, 101], EOT, 50, BeamOptions::default()).unwrap();
        assert_eq!(beam[0].tokens, vec![2, 3]);
        let want = 0.4f64.ln() + 0.95f64.ln();
        assert!((beam[0].sum_logprob - want).abs() < 1e-12, "{} vs {want}", beam[0].sum_logprob);
        assert_eq!(beam[0].token_logprobs.len(), 2);
        assert_eq!(beam[0].no_speech_prob, 0.25);
        // Per token the beam's choice is the better one.
        let per = |r: &Row| r.sum_logprob / r.tokens.len() as f64;
        assert!(per(&beam[0]) > per(&greedy[0]));
        assert_eq!(s.steps, 3, "five finished hypotheses end the search at the third step");
    }

    /// Several windows search side by side, each as it would alone; a window that is done keeps
    /// its rows (fed the end of text) until the others are.
    #[test]
    fn windows_search_independently() {
        let short = table_of(&[(&[], &[(EOT, 0.9), (5, 0.1)])]);
        let alone = |t: Table| search(&mut Scripted::new(vec![t], BEAM_SIZE), 1, &[100], EOT, 50, BeamOptions::default()).unwrap().remove(0);
        let (a, b) = (alone(short.clone()), alone(table()));
        let r = search(&mut Scripted::new(vec![short, table()], BEAM_SIZE), 2, &[100], EOT, 50, BeamOptions::default()).unwrap();
        assert_eq!(r, vec![a, b]);
        // Ending at once scores ln 0.9 (the rules forbid it on the model; this scorer has none).
        assert!(r[0].tokens.is_empty());
    }

    /// At the sample length the live hypotheses count as finished.
    #[test]
    fn the_sample_length_ends_the_search() {
        let mut s = Scripted::new(vec![table_of(&[(&[], &[(1, 0.5), (2, 0.5)]), (&[1], &[(3, 0.9)]), (&[2], &[(4, 0.8)])])], BEAM_SIZE);
        let r = search(&mut s, 1, &[100], EOT, 2, BeamOptions::default()).unwrap();
        assert_eq!(r[0].tokens, vec![1, 3]);
        assert_eq!(s.steps, 2);
    }

    #[test]
    fn patience_sets_how_many_finish() {
        assert_eq!(BeamOptions::default().max_candidates(), 5);
        assert_eq!(BeamOptions { beam: 5, patience: 2.0 }.max_candidates(), 10);
        assert_eq!(BeamOptions { beam: 0, patience: 0.0 }.max_candidates(), 1);
    }
}

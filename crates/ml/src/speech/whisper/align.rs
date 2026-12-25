//! Word timing from the decoder's cross-attention (openai's `find_alignment` and
//! faster-whisper's `add_word_timestamps`): the text is run through the decoder once more, the
//! cross-attention of the model's alignment heads is normalised per head, median-filtered and
//! averaged into a token × frame matrix, and dynamic time warping through it gives the frame where
//! each token starts. Words take the times of their first and last tokens, then the reference's
//! clean-ups apply (over-long words at sentence and pause boundaries, punctuation merged into the
//! neighbouring word, the segment's own timestamps where a word runs past them).

use crate::engine::{Job, JobError};

use super::model::{Cache, CrossKv, Whisper, softmax};
use super::tokenizer::Tokenizer;

/// Attention frames (20 ms each) per second.
pub const TOKENS_PER_SECOND: f64 = 50.0;
const MEDIAN_WIDTH: usize = 7;
pub const PREPEND_PUNCTUATION: &str = "\"'“¿([{-";
pub const APPEND_PUNCTUATION: &str = "\"'.。,，!！?？:：”)]}、";
const SENTENCE_END: &str = ".。!！?？";

/// One word as the aligner places it (seconds from the window start).
#[derive(Clone, Debug, PartialEq)]
pub struct WordTiming {
    pub word: String,
    pub tokens: Vec<u32>,
    pub start: f64,
    pub end: f64,
    pub probability: f64,
}

/// A recognised word (seconds from the start of the decoded audio).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub word: String,
    pub start: f64,
    pub end: f64,
    pub probability: f64,
}

/// A segment between two timestamp tokens of one window.
#[derive(Clone, Debug, PartialEq)]
pub struct SubSegment {
    pub start: f64,
    pub end: f64,
    pub tokens: Vec<u32>,
    pub words: Vec<Word>,
}

/// `x` reflected `pad` samples at both ends, then a running median of width `2·pad + 1`.
pub fn median_filter(x: &[f32], width: usize) -> Vec<f32> {
    let pad = width / 2;
    let n = x.len();
    if n <= pad {
        return x.to_vec();
    }
    let at = |i: i64| x.get(crate::speech::dsp::reflect_index(i, n)).copied().unwrap_or(0.0);
    let mut win = vec![0f32; width];
    (0..n)
        .map(|i| {
            for (k, w) in win.iter_mut().enumerate() {
                *w = at(i as i64 + k as i64 - pad as i64);
            }
            win.sort_by(f32::total_cmp);
            win.get(pad).copied().unwrap_or(0.0)
        })
        .collect()
}

/// Dynamic time warping through `cost` (`n × m`, row-major): the path as (row, column) pairs
/// from (0, 0) to (n−1, m−1), ties resolved as openai's `dtw_cpu`.
pub fn dtw(cost: &[f32], n: usize, m: usize) -> Vec<(usize, usize)> {
    let w = m + 1;
    let mut acc = vec![f64::INFINITY; (n + 1) * w];
    let mut trace = vec![-1i8; (n + 1) * w];
    if let Some(c) = acc.get_mut(0) {
        *c = 0.0;
    }
    for j in 1..=m {
        for i in 1..=n {
            let c0 = acc[(i - 1) * w + j - 1];
            let c1 = acc[(i - 1) * w + j];
            let c2 = acc[i * w + j - 1];
            let (c, t) = if c0 < c1 && c0 < c2 {
                (c0, 0)
            } else if c1 < c0 && c1 < c2 {
                (c1, 1)
            } else {
                (c2, 2)
            };
            acc[i * w + j] = f64::from(cost.get((i - 1) * m + j - 1).copied().unwrap_or(0.0)) + c;
            trace[i * w + j] = t;
        }
    }
    for j in 0..=m {
        trace[j] = 2;
    }
    for i in 0..=n {
        trace[i * w] = 1;
    }
    let (mut i, mut j) = (n, m);
    let mut path = Vec::with_capacity(n + m);
    while i > 0 || j > 0 {
        path.push((i.saturating_sub(1), j.saturating_sub(1)));
        match trace[i * w + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => i -= 1,
            _ => j -= 1,
        }
    }
    path.reverse();
    path
}

/// The words of `text_tokens` with times (seconds from the window start) and probabilities.
/// `num_frames`: mel frames of real audio in the window; `heads`: the alignment heads.
#[allow(clippy::too_many_arguments)]
pub fn find_alignment(
    model: &Whisper,
    cross: &CrossKv,
    tok: &Tokenizer,
    sot_sequence: &[u32],
    text_tokens: &[u32],
    num_frames: usize,
    heads: &[(usize, usize)],
    language: &str,
    job: &Job,
) -> Result<Vec<WordTiming>, JobError> {
    if text_tokens.is_empty() || heads.is_empty() {
        return Ok(Vec::new());
    }
    job.check()?;
    let mut tokens = sot_sequence.to_vec();
    tokens.push(tok.no_timestamps);
    tokens.extend_from_slice(text_tokens);
    tokens.push(tok.eot);
    if tokens.len() > model.dims.text_ctx {
        return Ok(Vec::new());
    }
    let out = model.decoder.forward(&tokens, cross, &mut Cache::default(), heads)?;
    let s0 = sot_sequence.len();
    let nt = text_tokens.len();
    // Probability of each text token, over the text vocabulary only.
    let logits = model.decoder.logits(&out.hidden.narrow(0, s0, nt)?)?.narrow(1, 0, tok.eot as usize)?.to_vec2::<f32>()?;
    let probs: Vec<f64> = logits.iter().zip(text_tokens).map(|(r, t)| softmax(r).get(*t as usize).copied().unwrap_or(0.0)).collect();
    // Cross-attention over the real audio: softmax per token, normalised per frame over the
    // tokens, median-filtered over time, averaged over the heads.
    let frames = (num_frames / 2).max(1);
    let rows = tokens.len();
    let mut matrix = vec![0f32; rows * frames];
    for s in &out.scores {
        let s = s.narrow(1, 0, frames.min(s.dim(1)?))?.to_vec2::<f32>()?;
        let f = s.first().map_or(0, Vec::len);
        let w: Vec<Vec<f64>> = s.iter().map(|r| softmax(r)).collect();
        let mut norm = vec![vec![0f32; f]; rows];
        for c in 0..f {
            let mean = w.iter().map(|r| r.get(c).copied().unwrap_or(0.0)).sum::<f64>() / rows as f64;
            let var = w.iter().map(|r| (r.get(c).copied().unwrap_or(0.0) - mean).powi(2)).sum::<f64>() / rows as f64;
            let std = var.sqrt();
            for (r, nr) in w.iter().zip(norm.iter_mut()) {
                if let (Some(v), Some(o)) = (r.get(c), nr.get_mut(c)) {
                    *o = if std > 0.0 { ((v - mean) / std) as f32 } else { 0.0 };
                }
            }
        }
        for (r, nr) in norm.iter().enumerate() {
            for (c, v) in median_filter(nr, MEDIAN_WIDTH).into_iter().enumerate() {
                if let Some(m) = matrix.get_mut(r * frames + c) {
                    *m += v / out.scores.len() as f32;
                }
            }
        }
    }
    // Rows from `<|notimestamps|>` (predicting the first text token) to the last text token
    // (predicting the end of text).
    let (r0, r1) = (s0, rows - 1);
    let cost: Vec<f32> = matrix.get(r0 * frames..r1 * frames).unwrap_or(&[]).iter().map(|v| -v).collect();
    let path = dtw(&cost, r1 - r0, frames);
    let mut with_eot = text_tokens.to_vec();
    with_eot.push(tok.eot);
    let words = tok.split_to_word_tokens(&with_eot, language);
    if words.len() <= 1 {
        return Ok(Vec::new());
    }
    let mut boundaries = vec![0usize];
    for (_, t) in words.iter().take(words.len() - 1) {
        boundaries.push(boundaries.last().copied().unwrap_or(0) + t.len());
    }
    let mut jump_times = Vec::new();
    let mut prev: Option<usize> = None;
    for (ti, fi) in &path {
        if prev != Some(*ti) {
            jump_times.push(*fi as f64 / TOKENS_PER_SECOND);
        }
        prev = Some(*ti);
    }
    let mut out_words = Vec::new();
    for (k, (word, toks)) in words.into_iter().enumerate() {
        let (Some(&a), Some(&b)) = (boundaries.get(k), boundaries.get(k + 1)) else { break };
        let (Some(&start), Some(&end)) = (jump_times.get(a), jump_times.get(b)) else { break };
        let slice = probs.get(a..b.min(probs.len())).unwrap_or(&[]);
        let probability = if slice.is_empty() { f64::NAN } else { slice.iter().sum::<f64>() / slice.len() as f64 };
        out_words.push(WordTiming { word, tokens: toks, start, end, probability });
    }
    Ok(out_words)
}

/// Merge leading punctuation into the next word and trailing punctuation into the previous one
/// (faster-whisper's `merge_punctuations`; `in` is Python's substring test).
pub fn merge_punctuations(a: &mut [WordTiming]) {
    if a.len() >= 2 {
        let mut i = a.len() as i64 - 2;
        let mut j = a.len() - 1;
        while i >= 0 {
            let iu = i as usize;
            let (prev_word, prev_tokens) = (a[iu].word.clone(), a[iu].tokens.clone());
            if prev_word.starts_with(' ') && PREPEND_PUNCTUATION.contains(prev_word.trim()) {
                a[j].word = format!("{prev_word}{}", a[j].word);
                let mut t = prev_tokens;
                t.extend_from_slice(&a[j].tokens);
                a[j].tokens = t;
                a[iu].word.clear();
                a[iu].tokens.clear();
            } else {
                j = iu;
            }
            i -= 1;
        }
    }
    let (mut i, mut j) = (0usize, 1usize);
    while j < a.len() {
        if !a[i].word.ends_with(' ') && APPEND_PUNCTUATION.contains(a[j].word.as_str()) {
            let (w, t) = (a[j].word.clone(), a[j].tokens.clone());
            a[i].word.push_str(&w);
            a[i].tokens.extend(t);
            a[j].word.clear();
            a[j].tokens.clear();
        } else {
            i = j;
        }
        j += 1;
    }
}

/// In languages written with spaces, a word whose text doesn't start with a space continues
/// the previous one ("note" "-passing" → "note-passing", "10" ".38" → "10.38", "p" ".m." →
/// "p.m."). faster-whisper keeps them apart and relies on the reader concatenating the texts
/// as they are; the captions join words with spaces, which showed "note -passing" and "10 .38".
/// Words stay inside their sub-segment; times span both parts.
pub fn join_unspaced_words(subs: &mut [SubSegment], language: &str) {
    if !super::tokenizer::spaces_between_words(language) {
        return;
    }
    for sub in subs.iter_mut() {
        let mut out: Vec<Word> = Vec::with_capacity(sub.words.len());
        for w in std::mem::take(&mut sub.words) {
            match out.last_mut() {
                Some(prev) if !w.word.is_empty() && !w.word.starts_with(char::is_whitespace) => {
                    let p = if prev.probability.is_finite() && w.probability.is_finite() {
                        (prev.probability + w.probability) / 2.0
                    } else {
                        prev.probability.min(w.probability)
                    };
                    prev.word.push_str(&w.word);
                    prev.end = prev.end.max(w.end);
                    prev.probability = p;
                }
                _ => out.push(w),
            }
        }
        sub.words = out;
    }
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn median(mut v: Vec<f64>) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// Give the window's sub-segments their words (faster-whisper's `add_word_timestamps` for one
/// window): `alignment` from [`find_alignment`] over all their text tokens, `time_offset` = the
/// window's start. Returns the new last-speech time.
pub fn add_word_timestamps(subs: &mut [SubSegment], mut alignment: Vec<WordTiming>, eot: u32, time_offset: f64, mut last_speech: f64) -> f64 {
    if subs.is_empty() {
        return last_speech;
    }
    let durations: Vec<f64> = alignment.iter().map(|w| w.end - w.start).filter(|d| *d != 0.0).collect();
    let med = median(durations.clone()).min(0.7);
    let max_d = med * 2.0;
    if !durations.is_empty() {
        for i in 1..alignment.len() {
            if alignment[i].end - alignment[i].start > max_d {
                if SENTENCE_END.contains(alignment[i].word.as_str()) {
                    alignment[i].end = alignment[i].start + max_d;
                } else if SENTENCE_END.contains(alignment[i - 1].word.as_str()) {
                    alignment[i].start = alignment[i].end - max_d;
                }
            }
        }
    }
    merge_punctuations(&mut alignment);
    let mut wi = 0usize;
    for sub in subs.iter_mut() {
        let n_text = sub.tokens.iter().filter(|t| **t < eot).count();
        let mut saved = 0usize;
        let mut words: Vec<Word> = Vec::new();
        while wi < alignment.len() && saved < n_text {
            let t = &alignment[wi];
            if !t.word.is_empty() {
                words.push(Word { word: t.word.clone(), start: round2(time_offset + t.start), end: round2(time_offset + t.end), probability: t.probability });
            }
            saved += t.tokens.len();
            wi += 1;
        }
        if let Some(first_end) = words.first().map(|w| w.end) {
            let first_dur = words.first().map_or(0.0, |w| w.end - w.start);
            let second = words.get(1).map(|w| (w.start, w.end));
            if first_end - last_speech > med * 4.0
                && (first_dur > max_d || second.is_some_and(|(_, e1)| e1 - words.first().map_or(0.0, |w| w.start) > max_d * 2.0))
            {
                if let Some((s1, e1)) = second
                    && e1 - s1 > max_d
                {
                    let boundary = (e1 / 2.0).max(e1 - max_d);
                    if let Some(w) = words.get_mut(0) {
                        w.end = boundary;
                    }
                    if let Some(w) = words.get_mut(1) {
                        w.start = boundary;
                    }
                }
                if let Some(w) = words.get_mut(0) {
                    w.start = (w.end - max_d).max(0.0);
                }
            }
            if let Some(w) = words.first_mut() {
                if sub.start < w.end && sub.start - 0.5 > w.start {
                    w.start = (w.end - med).min(sub.start).max(0.0);
                } else {
                    sub.start = w.start;
                }
            }
            if let Some(w) = words.last_mut() {
                if sub.end > w.start && sub.end + 0.5 < w.end {
                    w.end = (w.start + med).max(sub.end);
                } else {
                    sub.end = w.end;
                }
            }
            last_speech = sub.end;
        }
        sub.words = words;
    }
    last_speech
}

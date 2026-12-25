//! Decoding one 30 s window: the prompt, the logit rules of the reference implementation
//! (suppress blank, the suppress list, the timestamp rules, the first timestamp at most 1 s in),
//! greedy or sampled tokens, and the temperature fallback of faster-whisper's
//! `generate_with_fallback` (a decode whose average log-probability is below −1 or whose text
//! compresses by more than 2.4 — a repetition loop — is retried warmer).

use crate::engine::{Job, JobError};

use super::model::{BatchCache, Cache, CrossKv, CrossKvBatch, Whisper, log_softmax, row, softmax};
use super::rules::{RuleTokens, Rules};
use super::tokenizer::Tokenizer;

/// Temperatures tried in turn when a decode fails the quality checks.
pub const TEMPERATURES: [f64; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
pub const LOGPROB_THRESHOLD: f64 = -1.0;
pub const COMPRESSION_THRESHOLD: f64 = 2.4;
pub const NO_SPEECH_THRESHOLD: f64 = 0.6;
/// The first timestamp comes at most this far into the window (1 s, in 20 ms steps).
pub(super) const MAX_INITIAL_TIMESTAMP: u32 = 50;

/// The settings of one window's decode.
pub struct Options {
    /// Sorted token ids never produced.
    pub suppress: Vec<u32>,
    /// Without timestamps (plain text, no segments).
    pub without_timestamps: bool,
    /// Retry warmer when a decode fails the checks.
    pub fallback: bool,
}

/// One decode's result.
#[derive(Clone, Debug)]
pub struct Decoded {
    /// The sampled tokens (no end of text).
    pub tokens: Vec<u32>,
    pub avg_logprob: f64,
    pub no_speech_prob: f64,
    pub temperature: f64,
    pub compression: f64,
    /// The log-probability of each of `tokens` (for provisional word confidences).
    pub token_logprobs: Vec<f64>,
}

/// `len(text) / len(zlib(text))` of the UTF-8 bytes (zlib level 6, as Python's default).
pub fn compression_ratio(text: &str) -> f64 {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let z = miniz_oxide::deflate::compress_to_vec_zlib(bytes, 6);
    bytes.len() as f64 / z.len().max(1) as f64
}

/// The prompt: `<|startofprev|>` + the hotwords (when any) + `<|startoftranscript|><|lang|>
/// <|transcribe|>` (+ `<|notimestamps|>`). Returns it and the position of
/// `<|startoftranscript|>` (where the no-speech probability is read).
pub fn prompt(tok: &Tokenizer, language: u32, hotwords: &str, without_timestamps: bool, text_ctx: usize) -> (Vec<u32>, usize) {
    prompt_for(tok, language, false, hotwords, without_timestamps, text_ctx)
}

/// [`prompt`] for a task: `<|translate|>` in place of `<|transcribe|>` when
/// `translate`.
pub fn prompt_for(tok: &Tokenizer, language: u32, translate: bool, hotwords: &str, without_timestamps: bool, text_ctx: usize) -> (Vec<u32>, usize) {
    let mut p = Vec::new();
    let hot = hotwords.trim();
    if !hot.is_empty() {
        p.push(tok.sot_prev);
        let mut ids = tok.encode(&format!(" {hot}"));
        keep_tail(&mut ids, (text_ctx / 2).saturating_sub(1));
        p.extend(ids);
    }
    let sot_index = p.len();
    p.extend(tok.sot_sequence_for(language, translate));
    if without_timestamps {
        p.push(tok.no_timestamps);
    }
    (p, sot_index)
}

/// A prompt longer than `max` tokens loses its **front**: the style hint comes
/// last (after the hotwords), so a long vocabulary drops its earliest terms, never the hint (as
/// the reference keeps the prompt's last `max` tokens).
pub fn keep_tail(ids: &mut Vec<u32>, max: usize) {
    if ids.len() > max {
        ids.drain(..ids.len() - max);
    }
}

/// A small deterministic random source for sampled decodes (splitmix64).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    /// Uniform in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The reference's logit rules for the next token after `sampled` (the tokens after the prompt).
/// The host reference of [`Rules::mask`] (which greedy decodes use); sampled
/// decodes still run this one.
pub fn apply_rules(logits: &mut [f32], sampled: &[u32], tok: &RuleTokens, opts: &Options) {
    apply_index_rules(logits, sampled, tok, opts);
    let tb = tok.timestamp_begin as usize;
    if !opts.without_timestamps && timestamp_mass_wins(logits, tb) {
        for v in logits.iter_mut().take(tb) {
            *v = f32::NEG_INFINITY;
        }
    }
}

/// [`apply_rules`] up to the timestamp-mass rule: the suppress sets and the rules by index.
pub fn apply_index_rules(logits: &mut [f32], sampled: &[u32], tok: &RuleTokens, opts: &Options) {
    let ninf = f32::NEG_INFINITY;
    let set = |logits: &mut [f32], t: u32| {
        if let Some(v) = logits.get_mut(t as usize) {
            *v = ninf;
        }
    };
    if sampled.is_empty() {
        // Suppress blank: no space or end of text first.
        for &t in &tok.blank {
            set(logits, t);
        }
        set(logits, tok.eot);
    }
    for &t in &opts.suppress {
        set(logits, t);
    }
    let tb = tok.timestamp_begin as usize;
    let eot = tok.eot as usize;
    if opts.without_timestamps {
        for v in logits.iter_mut().skip(tb) {
            *v = ninf;
        }
        return;
    }
    set(logits, tok.no_timestamps);
    let is_ts = |t: &u32| *t >= tok.timestamp_begin;
    let last_ts = sampled.last().is_some_and(is_ts);
    let penultimate_ts = sampled.len() < 2 || sampled.get(sampled.len() - 2).is_some_and(is_ts);
    if last_ts {
        if penultimate_ts {
            for v in logits.iter_mut().skip(tb) {
                *v = ninf;
            }
        } else {
            for v in logits.iter_mut().take(eot) {
                *v = ninf;
            }
        }
    }
    if let Some(&last) = sampled.iter().rev().find(|t| is_ts(t)) {
        // Timestamps never go back; a segment is never empty.
        let floor = if last_ts && !penultimate_ts { last } else { last + 1 };
        for v in logits.iter_mut().take(floor as usize).skip(tb) {
            *v = ninf;
        }
    }
    if sampled.is_empty() {
        for v in logits.iter_mut().take(tb) {
            *v = ninf;
        }
        for v in logits.iter_mut().skip(tb + MAX_INITIAL_TIMESTAMP as usize + 1) {
            *v = ninf;
        }
    }
}

/// When the timestamps together are likelier than any text token (`logits` with the index rules
/// applied), a timestamp is taken.
pub fn timestamp_mass_wins(logits: &[f32], tb: usize) -> bool {
    let lp = log_softmax(logits);
    let ts_mass = {
        let tail = lp.get(tb..).unwrap_or(&[]);
        let m = tail.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if m.is_finite() { m + tail.iter().map(|v| (v - m).exp()).sum::<f64>().ln() } else { f64::NEG_INFINITY }
    };
    let text_max = lp.get(..tb).unwrap_or(&[]).iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ts_mass > text_max
}

/// The next token of a ruled row: the first largest logit at temperature 0, else a sample.
pub fn pick(logits: &[f32], temperature: f64, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, v) in logits.iter().enumerate() {
            if *v > bv {
                bv = *v;
                best = i;
            }
        }
        return best as u32;
    }
    let scaled: Vec<f32> = logits.iter().map(|v| (f64::from(*v) / temperature) as f32).collect();
    let p = softmax(&scaled);
    let mut r = rng.next_f64();
    for (i, q) in p.iter().enumerate() {
        r -= q;
        if r <= 0.0 && *q > 0.0 {
            return i as u32;
        }
    }
    p.iter().rposition(|q| *q > 0.0).unwrap_or(0) as u32
}

/// One decode at `temperature`. `rules` were built for `opts`.
#[allow(clippy::too_many_arguments)]
pub fn decode_once(
    model: &Whisper,
    cross: &CrossKv,
    tok: &Tokenizer,
    prompt: &[u32],
    sot_index: usize,
    opts: &Options,
    rules: &Rules,
    temperature: f64,
    rng: &mut Rng,
    job: &Job,
) -> Result<Decoded, JobError> {
    let text_ctx = model.dims.text_ctx;
    let sample_len = (text_ctx / 2).min(text_ctx.saturating_sub(prompt.len()));
    let mut cache = Cache::default();
    let mut sampled: Vec<u32> = Vec::new();
    let mut sum_logprob = 0f64;
    let mut no_speech_prob = 0f64;
    let mut token_logprobs: Vec<f64> = Vec::new();
    let mut input: Vec<u32> = prompt.to_vec();
    loop {
        job.check()?;
        let out = model.decoder.forward(&input, cross, &mut cache, &[])?;
        let n = input.len();
        let first = sampled.is_empty();
        let logits = model.decoder.logits(&out.hidden.narrow(0, n - 1, 1)?)?;
        let next = if temperature <= 0.0 {
            // Greedy on the device: only (token, log-probability) come back.
            let at_sot = if first { Some(model.decoder.logits(&out.hidden.narrow(0, sot_index, 1)?)?) } else { None };
            let ruled = rules.mask(&logits, &sampled)?;
            let g = rules.greedy(&ruled, at_sot.as_ref().map(|t| (t, tok.no_speech)))?;
            if let Some(p) = g.no_speech_prob {
                no_speech_prob = p;
            }
            sum_logprob += g.logprob;
            token_logprobs.push(g.logprob);
            g.token
        } else {
            // Sampling stays on the host, so the seeded `Rng` gives the same tokens every time.
            if first {
                let at_sot = model.decoder.logits(&out.hidden.narrow(0, sot_index, 1)?)?;
                let p = softmax(&row(&at_sot, 0)?);
                no_speech_prob = p.get(tok.no_speech as usize).copied().unwrap_or(0.0);
            }
            let mut logits = row(&logits, 0)?;
            apply_rules(&mut logits, &sampled, &rules.tokens, opts);
            let next = pick(&logits, temperature, rng);
            let lp = log_softmax(&logits);
            let l = lp.get(next as usize).copied().unwrap_or(f64::NEG_INFINITY);
            sum_logprob += l;
            token_logprobs.push(l);
            next
        };
        if next == tok.eot {
            break;
        }
        sampled.push(next);
        if sampled.len() >= sample_len || cache.len >= text_ctx {
            break;
        }
        input = vec![next];
    }
    let text = tok.decode(&sampled);
    // The end of text's own log-probability counts in the average, not in the tokens'.
    token_logprobs.truncate(sampled.len());
    Ok(Decoded {
        avg_logprob: sum_logprob / (sampled.len() + 1) as f64,
        compression: compression_ratio(text.trim()),
        tokens: sampled,
        no_speech_prob,
        temperature,
        token_logprobs,
    })
}

/// Decode a window, retrying at higher temperatures when the result fails the checks; the
/// final pick is the best of the tries (highest average log-probability among those that
/// don't loop), as faster-whisper does. `rules` were built for `opts`.
#[allow(clippy::too_many_arguments)]
pub fn decode_with_fallback(
    model: &Whisper,
    cross: &CrossKv,
    tok: &Tokenizer,
    prompt: &[u32],
    sot_index: usize,
    opts: &Options,
    rules: &Rules,
    rng: &mut Rng,
    job: &Job,
) -> Result<Decoded, JobError> {
    fallback_after(None, model, cross, tok, prompt, sot_index, opts, rules, rng, job)
}

/// [`decode_with_fallback`] whose temperature-0 decode is `first` when given (a
/// batched decode's row): the same checks, the same warmer retries of this window alone.
#[allow(clippy::too_many_arguments)]
pub fn fallback_after(
    first: Option<Decoded>,
    model: &Whisper,
    cross: &CrossKv,
    tok: &Tokenizer,
    prompt: &[u32],
    sot_index: usize,
    opts: &Options,
    rules: &Rules,
    rng: &mut Rng,
    job: &Job,
) -> Result<Decoded, JobError> {
    let mut first = first;
    let temps: &[f64] = if opts.fallback { &TEMPERATURES } else { &TEMPERATURES[..1] };
    let mut all: Vec<Decoded> = Vec::new();
    let mut below: Vec<Decoded> = Vec::new();
    let mut last_t = 0.0;
    for &t in temps {
        last_t = t;
        // The first temperature is 0: a given greedy result stands for it.
        let d = match first.take() {
            Some(d) => d,
            None => decode_once(model, cross, tok, prompt, sot_index, opts, rules, t, rng, job)?,
        };
        let mut needs = false;
        if d.compression > COMPRESSION_THRESHOLD {
            needs = true;
        } else {
            below.push(d.clone());
        }
        if d.avg_logprob < LOGPROB_THRESHOLD {
            needs = true;
        }
        if d.no_speech_prob > NO_SPEECH_THRESHOLD && d.avg_logprob < LOGPROB_THRESHOLD {
            // Silence: no point retrying.
            needs = false;
        }
        all.push(d.clone());
        if !needs {
            return Ok(d);
        }
    }
    let pool = if below.is_empty() { all } else { below };
    let mut best = pool.into_iter().max_by(|a, b| a.avg_logprob.total_cmp(&b.avg_logprob)).ok_or_else(|| JobError::internal("no decode"))?;
    best.temperature = last_t;
    Ok(best)
}

/// One row of a batched greedy decode ([`greedy_batch`]): the sampled tokens (no
/// end of text), each token's log-probability, their sum with the end of text's, and the
/// no-speech probability.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub tokens: Vec<u32>,
    pub token_logprobs: Vec<f64>,
    pub sum_logprob: f64,
    pub no_speech_prob: f64,
}

impl Row {
    /// The row as a temperature-0 [`Decoded`] (its text decoded with `tok` for the compression).
    pub fn decoded(self, tok: &Tokenizer) -> Decoded {
        let text = tok.decode(&self.tokens);
        Decoded {
            avg_logprob: self.sum_logprob / (self.tokens.len() + 1) as f64,
            compression: compression_ratio(text.trim()),
            tokens: self.tokens,
            no_speech_prob: self.no_speech_prob,
            temperature: 0.0,
            token_logprobs: self.token_logprobs,
        }
    }
}

/// Greedy decodes of every window of `cross` at once, with the same prompt (no
/// previous-text conditioning): each row is what [`decode_once`] at temperature 0 gives that
/// window alone. A row that ends (end of text, or its sample length) keeps feeding the end of
/// text, and its outputs are ignored, until every row has ended. `no_speech` is the no-speech
/// token. Tokenizer-free, so the caller decodes the texts ([`Row::decoded`]).
pub fn greedy_batch(
    model: &Whisper,
    cross: &CrossKvBatch,
    prompt: &[u32],
    sot_index: usize,
    rules: &Rules,
    no_speech: u32,
    job: &Job,
) -> Result<Vec<Row>, JobError> {
    let b = cross.rows();
    let eot = rules.tokens.eot;
    let text_ctx = model.dims.text_ctx;
    let sample_len = (text_ctx / 2).min(text_ctx.saturating_sub(prompt.len()));
    if b == 0 {
        return Ok(Vec::new());
    }
    let mut cache = BatchCache::default();
    let mut rows: Vec<Row> = vec![Row::default(); b];
    let mut done = vec![false; b];
    let mut input: Vec<u32> = prompt.iter().copied().cycle().take(prompt.len() * b).collect();
    let mut n = prompt.len();
    let mut first = true;
    loop {
        job.check()?;
        let hidden = model.decoder.forward_batch(&input, cross, &mut cache)?;
        let d = hidden.dim(1)?;
        let hidden = hidden.reshape((b, n, d))?;
        let logits = model.decoder.logits(&hidden.narrow(1, n - 1, 1)?.squeeze(1)?.contiguous()?)?;
        let at_sot = if first { Some(model.decoder.logits(&hidden.narrow(1, sot_index, 1)?.squeeze(1)?.contiguous()?)?) } else { None };
        let sampled: Vec<&[u32]> = rows.iter().map(|r| r.tokens.as_slice()).collect();
        let ruled = rules.mask_rows(&logits, &sampled)?;
        let picks = rules.greedy_rows(&ruled, at_sot.as_ref().map(|t| (t, no_speech)))?;
        let mut next = Vec::with_capacity(b);
        for ((row, finished), g) in rows.iter_mut().zip(done.iter_mut()).zip(picks) {
            if *finished {
                next.push(eot);
                continue;
            }
            if let Some(p) = g.no_speech_prob {
                row.no_speech_prob = p;
            }
            row.sum_logprob += g.logprob;
            if g.token == eot {
                *finished = true;
                next.push(eot);
                continue;
            }
            row.tokens.push(g.token);
            row.token_logprobs.push(g.logprob);
            if row.tokens.len() >= sample_len || cache.len >= text_ctx {
                *finished = true;
            }
            next.push(g.token);
        }
        if done.iter().all(|f| *f) {
            break;
        }
        input = next;
        n = 1;
        first = false;
    }
    Ok(rows)
}

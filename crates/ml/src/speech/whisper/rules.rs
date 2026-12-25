//! The decoder's logit rules and the greedy pick on the device.
//!
//! [`super::decode::apply_rules`] is the reference (the sampled fallback decodes still run it on
//! the host, with their seeded random source); [`Rules::mask`] gives the same row bit for bit
//! without copying it down: the masks that don't change during a decode are built once
//! ([`Rules::new`]), and per token the host only works out a few index bounds from the tokens
//! sampled so far. [`Rules::greedy`] then picks the first largest logit and its log-probability
//! on the device, so one copy of two (on the first step three) numbers comes back per token
//! instead of a whole vocabulary row.
//!
//! Every bound is an index compared with an `f32` `arange` (exact: vocabularies are far below
//! 2^24), and a masked logit is replaced (`where_cond`), never added to, so the values that stay
//! are the model's own.

use candle_core::{DType, Device, Tensor};

use super::decode::{MAX_INITIAL_TIMESTAMP, Options};
use super::tokenizer::Tokenizer;

/// The token ids the rules need.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleTokens {
    pub eot: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
    /// The tokens of a lone space, suppressed with the end of text on the first step.
    pub blank: Vec<u32>,
}

impl RuleTokens {
    pub fn of(tok: &Tokenizer) -> RuleTokens {
        RuleTokens { eot: tok.eot, no_timestamps: tok.no_timestamps, timestamp_begin: tok.timestamp_begin, blank: tok.encode(" ") }
    }
}

/// What one greedy step returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Greedy {
    pub token: u32,
    /// `log_softmax` of the masked row at `token`.
    pub logprob: f64,
    /// The no-speech probability, when the step was asked for it.
    pub no_speech_prob: Option<f64>,
}

/// The index bounds of one step's masks: everything below `low`, in `[mid.0, mid.1)` and from
/// `high` on is masked (besides the fixed masks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    pub low: u32,
    pub mid: (u32, u32),
    pub high: u32,
}

/// The rules of one decode setup (a tokenizer, [`Options`] and a vocabulary on one device).
pub struct Rules {
    pub tokens: RuleTokens,
    without_timestamps: bool,
    vocab: usize,
    /// `0, 1, …, vocab − 1` (f32).
    ids: Tensor,
    /// Masked on every step after the first (u8): the suppress list and `<|notimestamps|>`, or
    /// with `without_timestamps` every timestamp.
    later: Tensor,
    /// Masked on the first step (u8): `later`, the blank tokens and the end of text.
    first: Tensor,
    /// The text and special tokens, below the first timestamp (u8).
    text: Tensor,
    /// `−∞` in every position (f32).
    ninf: Tensor,
    /// `vocab` in every position (f32): the tie-break's "no index".
    beyond: Tensor,
}

impl Rules {
    /// The masks for `opts` (whose `suppress` and `without_timestamps` they bake in) over a
    /// `vocab`-wide logit row on `device`.
    pub fn new(tokens: RuleTokens, opts: &Options, vocab: usize, device: &Device) -> candle_core::Result<Rules> {
        let tb = tokens.timestamp_begin as usize;
        if tb == 0 || tb >= vocab {
            candle_core::bail!("rules: the timestamps begin at {tb}, outside a vocabulary of {vocab}");
        }
        let set = |m: &mut [u8], t: u32| {
            if let Some(x) = m.get_mut(t as usize) {
                *x = 1;
            }
        };
        let mut later = vec![0u8; vocab];
        for &t in &opts.suppress {
            set(&mut later, t);
        }
        if opts.without_timestamps {
            for x in later.iter_mut().skip(tb) {
                *x = 1;
            }
        } else {
            set(&mut later, tokens.no_timestamps);
        }
        let mut first = later.clone();
        for &t in &tokens.blank {
            set(&mut first, t);
        }
        set(&mut first, tokens.eot);
        let text: Vec<u8> = (0..vocab).map(|i| u8::from(i < tb)).collect();
        let ids: Vec<f32> = (0..vocab).map(|i| i as f32).collect();
        Ok(Rules {
            without_timestamps: opts.without_timestamps,
            vocab,
            ids: Tensor::from_vec(ids, vocab, device)?,
            later: Tensor::from_vec(later, vocab, device)?,
            first: Tensor::from_vec(first, vocab, device)?,
            text: Tensor::from_vec(text, vocab, device)?,
            ninf: Tensor::full(f32::NEG_INFINITY, vocab, device)?,
            beyond: Tensor::full(vocab as f32, vocab, device)?,
            tokens,
        })
    }

    /// The step's index bounds after `sampled` (the timestamp rules of `apply_rules`: pairs,
    /// "timestamps never go back", the first timestamp at most 1 s in). Without timestamps
    /// nothing is masked by index (the fixed mask holds every timestamp).
    pub fn bounds(&self, sampled: &[u32]) -> Bounds {
        let vocab = u32::try_from(self.vocab).unwrap_or(u32::MAX);
        let mut b = Bounds { low: 0, mid: (0, 0), high: vocab };
        if self.without_timestamps {
            return b;
        }
        let tb = self.tokens.timestamp_begin;
        let is_ts = |t: &u32| *t >= tb;
        let last_ts = sampled.last().is_some_and(is_ts);
        let penultimate_ts = sampled.len() < 2 || sampled.get(sampled.len() - 2).is_some_and(is_ts);
        if last_ts {
            if penultimate_ts {
                b.high = b.high.min(tb);
            } else {
                b.low = b.low.max(self.tokens.eot);
            }
        }
        if let Some(&last) = sampled.iter().rev().find(|t| is_ts(t)) {
            let floor = if last_ts && !penultimate_ts { last } else { last.saturating_add(1) };
            b.mid = (tb, floor);
        }
        if sampled.is_empty() {
            b.low = b.low.max(tb);
            b.high = b.high.min(tb.saturating_add(MAX_INITIAL_TIMESTAMP + 1));
        }
        b
    }

    /// `logits` (the next token's row, `vocab` or `1 × vocab`, f32) with the rules applied after
    /// `sampled`: the masked positions are `−∞`, the others unchanged.
    pub fn mask(&self, logits: &Tensor, sampled: &[u32]) -> candle_core::Result<Tensor> {
        let logits = logits.flatten_all()?.to_dtype(DType::F32)?;
        if logits.dim(0)? != self.vocab {
            candle_core::bail!("rules: a row of {} logits for a vocabulary of {}", logits.dim(0)?, self.vocab);
        }
        let fixed = if sampled.is_empty() { &self.first } else { &self.later };
        let mut row = if self.without_timestamps {
            fixed.where_cond(&self.ninf, &logits)?
        } else {
            let b = self.bounds(sampled);
            // One small upload per token; each bound is compared as a broadcast view.
            let t = Tensor::new(&[b.low as f32, b.mid.0 as f32, b.mid.1 as f32, b.high as f32], logits.device())?;
            let at = |i: usize| t.narrow(0, i, 1)?.broadcast_as(self.vocab);
            let low = self.ids.lt(&at(0)?)?;
            let mid = self.ids.ge(&at(1)?)?.mul(&self.ids.lt(&at(2)?)?)?;
            let high = self.ids.ge(&at(3)?)?;
            let mask = fixed.maximum(&low)?.maximum(&mid)?.maximum(&high)?;
            mask.where_cond(&self.ninf, &logits)?
        };
        if !self.without_timestamps {
            // When the timestamps together are likelier than any text token, take a timestamp:
            // `logsumexp(log_softmax(x)[ts]) > max(log_softmax(x)[text])` is
            // `logsumexp(x[ts]) > max(x[text])` (both sides less the same normaliser), in f64 as
            // the host does it. All timestamps masked: the sum is NaN and the comparison false,
            // as the host's −∞ > max.
            let tb = self.tokens.timestamp_begin as usize;
            let ts = row.narrow(0, tb, self.vocab - tb)?.to_dtype(DType::F64)?.log_sum_exp(0)?;
            let text_max = row.narrow(0, 0, tb)?.max(0)?.to_dtype(DType::F64)?;
            let wins = ts.gt(&text_max)?;
            row = self.text.broadcast_mul(&wins)?.where_cond(&self.ninf, &row)?;
        }
        Ok(row)
    }

    /// The greedy pick of a masked row (the first largest logit, as the host's `pick`) and its
    /// log-probability; with `at_sot` (the `<|startoftranscript|>` row's logits and the
    /// no-speech token) also the no-speech probability. One copy to the host.
    pub fn greedy(&self, row: &Tensor, at_sot: Option<(&Tensor, u32)>) -> candle_core::Result<Greedy> {
        let row = row.flatten_all()?;
        if row.dim(0)? != self.vocab {
            candle_core::bail!("rules: a row of {} logits for a vocabulary of {}", row.dim(0)?, self.vocab);
        }
        let mx = row.max_keepdim(0)?;
        let token = row.broadcast_eq(&mx)?.where_cond(&self.ids, &self.beyond)?.min_keepdim(0)?.to_dtype(DType::F64)?;
        // As the host's `log_softmax`: `x − max` in f32, the rest in f64.
        let mx64 = mx.to_dtype(DType::F64)?;
        let sum = row.broadcast_sub(&mx)?.to_dtype(DType::F64)?.exp()?.sum_keepdim(0)?;
        let logprob = mx64.sub(&sum.log()?.add(&mx64)?)?;
        let mut parts = vec![token, logprob];
        let mut want_no_speech = false;
        let mut no_speech_prob = None;
        if let Some((sot, no_speech)) = at_sot {
            let sot = sot.flatten_all()?.to_dtype(DType::F32)?;
            if (no_speech as usize) < sot.dim(0)? {
                let m = sot.max_keepdim(0)?;
                let e = sot.broadcast_sub(&m)?.to_dtype(DType::F64)?.exp()?;
                let s = e.sum_keepdim(0)?;
                parts.push(e.narrow(0, no_speech as usize, 1)?.div(&s)?);
                want_no_speech = true;
            } else {
                no_speech_prob = Some(0.0);
            }
        }
        let v = Tensor::cat(&parts, 0)?.to_vec1::<f64>()?;
        let t = v.first().copied().unwrap_or(f64::NAN);
        if !(0.0..self.vocab as f64).contains(&t) {
            candle_core::bail!("rules: no greedy token in the row (got {t})");
        }
        // A row with nothing left: the host's −∞ log-probability and zero probability.
        let logprob = v.get(1).copied().filter(|l| !l.is_nan()).unwrap_or(f64::NEG_INFINITY);
        if want_no_speech {
            no_speech_prob = Some(v.get(2).copied().filter(|p| !p.is_nan()).unwrap_or(0.0));
        }
        Ok(Greedy { token: t as u32, logprob, no_speech_prob })
    }

    /// [`Self::mask`] for `B` rows at once (a batched decode): `logits` is
    /// `B × vocab` (f32), `sampled[i]` row `i`'s tokens so far. Each row gets exactly what
    /// [`Self::mask`] gives it alone: one `B × 5` upload per step (the bounds and whether the
    /// row is at its first step), the masks broadcast over the rows.
    pub fn mask_rows(&self, logits: &Tensor, sampled: &[&[u32]]) -> candle_core::Result<Tensor> {
        let logits = logits.to_dtype(DType::F32)?;
        let (b, vocab) = logits.dims2()?;
        if vocab != self.vocab || b != sampled.len() {
            candle_core::bail!("rules: {b} rows of {vocab} logits for {} histories and a vocabulary of {}", sampled.len(), self.vocab);
        }
        let device = logits.device();
        let mut table = Vec::with_capacity(b * 5);
        for s in sampled {
            let bd = self.bounds(s);
            table.extend([bd.low as f32, bd.mid.0 as f32, bd.mid.1 as f32, bd.high as f32, if s.is_empty() { 1.0 } else { 0.0 }]);
        }
        let t = Tensor::from_vec(table, (b, 5), device)?;
        let col = |i: usize| t.narrow(1, i, 1);
        let ids = self.ids.unsqueeze(0)?;
        // `first` holds `later`: a first-step row takes `first`, the others `later`.
        let is_first = col(4)?.to_dtype(DType::U8)?;
        let fixed = self.first.unsqueeze(0)?.broadcast_mul(&is_first)?.broadcast_maximum(&self.later.unsqueeze(0)?)?;
        let ninf = self.ninf.unsqueeze(0)?.broadcast_as((b, vocab))?;
        let mut rows = if self.without_timestamps {
            fixed.where_cond(&ninf, &logits)?
        } else {
            let low = ids.broadcast_lt(&col(0)?)?;
            let mid = ids.broadcast_ge(&col(1)?)?.mul(&ids.broadcast_lt(&col(2)?)?)?;
            let high = ids.broadcast_ge(&col(3)?)?;
            let mask = fixed.maximum(&low)?.maximum(&mid)?.maximum(&high)?;
            mask.where_cond(&ninf, &logits)?
        };
        if !self.without_timestamps {
            // The timestamp-mass rule per row, as in `mask`.
            let tb = self.tokens.timestamp_begin as usize;
            let ts = rows.narrow(1, tb, self.vocab - tb)?.to_dtype(DType::F64)?.log_sum_exp(1)?;
            let text_max = rows.narrow(1, 0, tb)?.max(1)?.to_dtype(DType::F64)?;
            let wins = ts.gt(&text_max)?.unsqueeze(1)?;
            rows = self.text.unsqueeze(0)?.broadcast_mul(&wins)?.where_cond(&ninf, &rows)?;
        }
        Ok(rows)
    }

    /// [`Self::greedy`] for `B` masked rows (`B × vocab`); `at_sot` the rows'
    /// `<|startoftranscript|>` logits (`B × vocab`) and the no-speech token. One copy to the host.
    pub fn greedy_rows(&self, rows: &Tensor, at_sot: Option<(&Tensor, u32)>) -> candle_core::Result<Vec<Greedy>> {
        let (b, vocab) = rows.dims2()?;
        if vocab != self.vocab {
            candle_core::bail!("rules: rows of {vocab} logits for a vocabulary of {}", self.vocab);
        }
        let ids = self.ids.unsqueeze(0)?.broadcast_as((b, vocab))?;
        let beyond = self.beyond.unsqueeze(0)?.broadcast_as((b, vocab))?;
        let mx = rows.max_keepdim(1)?;
        let token = rows.broadcast_eq(&mx)?.where_cond(&ids, &beyond)?.min_keepdim(1)?.to_dtype(DType::F64)?;
        let mx64 = mx.to_dtype(DType::F64)?;
        let sum = rows.broadcast_sub(&mx)?.to_dtype(DType::F64)?.exp()?.sum_keepdim(1)?;
        let logprob = mx64.sub(&sum.log()?.add(&mx64)?)?;
        let mut parts = vec![token, logprob];
        let mut no_speech = None;
        if let Some((sot, ns)) = at_sot {
            let sot = sot.to_dtype(DType::F32)?;
            if (ns as usize) < sot.dim(1)? {
                let m = sot.max_keepdim(1)?;
                let e = sot.broadcast_sub(&m)?.to_dtype(DType::F64)?.exp()?;
                let s = e.sum_keepdim(1)?;
                parts.push(e.narrow(1, ns as usize, 1)?.div(&s)?);
                no_speech = Some(true);
            } else {
                no_speech = Some(false);
            }
        }
        let v = Tensor::cat(&parts, 1)?.to_vec2::<f64>()?;
        let mut out = Vec::with_capacity(b);
        for r in v {
            let t = r.first().copied().unwrap_or(f64::NAN);
            if !(0.0..self.vocab as f64).contains(&t) {
                candle_core::bail!("rules: no greedy token in the row (got {t})");
            }
            let logprob = r.get(1).copied().filter(|l| !l.is_nan()).unwrap_or(f64::NEG_INFINITY);
            let no_speech_prob = match no_speech {
                Some(true) => Some(r.get(2).copied().filter(|p| !p.is_nan()).unwrap_or(0.0)),
                Some(false) => Some(0.0),
                None => None,
            };
            out.push(Greedy { token: t as u32, logprob, no_speech_prob });
        }
        Ok(out)
    }
    /// The `k` best tokens of each of `B` masked rows (`B × vocab`), best first
    /// (equal logits: the lower id first, as [`Self::greedy`]), with their log-probabilities as
    /// [`Self::greedy`] computes them; with `at_sot` also each row's no-speech probability. A
    /// masked token comes back with a log-probability of −∞ (NaN when the whole row is masked).
    /// One copy to the host.
    pub fn top_rows(&self, rows: &Tensor, k: usize, at_sot: Option<(&Tensor, u32)>) -> candle_core::Result<(Vec<Vec<(u32, f64)>>, Option<Vec<f64>>)> {
        let (b, vocab) = rows.dims2()?;
        if vocab != self.vocab {
            candle_core::bail!("rules: rows of {vocab} logits for a vocabulary of {}", self.vocab);
        }
        let rows = rows.to_dtype(DType::F32)?;
        let ids = self.ids.unsqueeze(0)?.broadcast_as((b, vocab))?;
        let beyond = self.beyond.unsqueeze(0)?.broadcast_as((b, vocab))?;
        let ninf = self.ninf.unsqueeze(0)?.broadcast_as((b, vocab))?;
        let mx = rows.max_keepdim(1)?;
        let mx64 = mx.to_dtype(DType::F64)?;
        // `log Σ exp(x)` as the greedy pick has it: `x − max` in f32, the rest in f64.
        let lse = rows.broadcast_sub(&mx)?.to_dtype(DType::F64)?.exp()?.sum_keepdim(1)?.log()?.add(&mx64)?;
        let mut cur = rows;
        let mut parts = Vec::with_capacity(2 * k + 1);
        for _ in 0..k {
            let m = cur.max_keepdim(1)?;
            let token = cur.broadcast_eq(&m)?.where_cond(&ids, &beyond)?.min_keepdim(1)?;
            parts.push(token.to_dtype(DType::F64)?);
            parts.push(m.to_dtype(DType::F64)?.sub(&lse)?);
            cur = ids.broadcast_eq(&token)?.where_cond(&ninf, &cur)?;
        }
        let mut no_speech = None;
        if let Some((sot, ns)) = at_sot {
            let sot = sot.to_dtype(DType::F32)?;
            if (ns as usize) < sot.dim(1)? {
                let m = sot.max_keepdim(1)?;
                let e = sot.broadcast_sub(&m)?.to_dtype(DType::F64)?.exp()?;
                let s = e.sum_keepdim(1)?;
                parts.push(e.narrow(1, ns as usize, 1)?.div(&s)?);
                no_speech = Some(true);
            } else {
                no_speech = Some(false);
            }
        }
        if parts.is_empty() {
            return Ok((vec![Vec::new(); b], None));
        }
        let v = Tensor::cat(&parts, 1)?.to_vec2::<f64>()?;
        let mut out = Vec::with_capacity(b);
        let mut ns = Vec::with_capacity(b);
        for r in v {
            let mut c = Vec::with_capacity(k);
            for j in 0..k {
                let t = r.get(2 * j).copied().unwrap_or(f64::NAN);
                if !(0.0..self.vocab as f64).contains(&t) {
                    break;
                }
                c.push((t as u32, r.get(2 * j + 1).copied().unwrap_or(f64::NAN)));
            }
            out.push(c);
            ns.push(match no_speech {
                Some(true) => r.get(2 * k).copied().filter(|p| !p.is_nan()).unwrap_or(0.0),
                _ => 0.0,
            });
        }
        Ok((out, no_speech.map(|_| ns)))
    }
}

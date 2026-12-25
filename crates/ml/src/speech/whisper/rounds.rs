//! Batched decoding of long speech in rounds.
//!
//! The window loop ([`super::transcribe::run`]) decodes one 30 s window at a time and starts the
//! next where the last one's words ended. On long speech this file does instead:
//!
//! 1. **Pieces** ([`pieces`]): the VAD's speech regions are joined into pieces of at most 30 s of
//!    stream time (a piece closes when the next region would pass 30 s); a single region longer
//!    than that is cut at its quietest 200 ms within the last 10 s before the limit. Without the
//!    VAD the stream is cut every 30 s.
//! 2. **Rounds** ([`drive`]): every piece is decoded, `N` at a time (the batched encoder and
//!    greedy decoder, [`decode::greedy_batch`]; a row that fails the quality checks is decoded
//!    again alone with the temperature fallback). Each piece is split at its timestamps and its
//!    words timed as a window is; what it left out becomes **leftover pieces**
//!    ([`follow_up`]): speech the model skipped (the window loop's `skipped_speech` test, run
//!    per piece: the skipped stretch is decoded alone and the rest of the piece again), an early
//!    stop (decoded again from the last word), or an unfinished last segment. The leftovers are
//!    the next round's pieces, decoded the same way; at most [`MAX_ROUNDS`] rounds. Leftovers
//!    that are recovery windows run through the same anomaly filters as the loop's.
//! 3. The segments of every round are merged in time order and mapped back to the audio.
//!
//! The window loop stays for short speech (one window), the CPU and `batch == 1` (retry level
//! [`LEVELS`]). The model's own word timing (DTW) runs per piece on the piece's row of the
//! batch; with `segment_word_times` words get provisional times instead ([`provisional`]).
//! `job.checkpoint()` runs before every batch: a viewer job waiting meanwhile runs nested there.

use candle_core::Tensor;

use crate::engine::{Job, JobError};
use crate::speech::timing::{self, Timings};

use super::Recogniser;
use super::align::{SubSegment, WordTiming, add_word_timestamps, find_alignment};
use super::decode::{self, Decoded, Options, Rng};
use super::mel::{HOP, WINDOW_FRAMES};
use super::rules::{RuleTokens, Rules};
use super::tokenizer::Tokenizer;
use super::transcribe::{
    EARLY_STOP, FRAMES_PER_SECOND, Output, RoundCount, Segment, Settings, detect_language, doubtful, is_segment_anomaly, last_end, prompt_text, settle,
    skipped_speech, split_by_timestamps, window, word_language,
};
use super::vad::{self, ChunkMap};

/// Retry levels after running out of video memory: the batch halves per level (8 → 4 → 2), the
/// last level decodes one window at a time ([`batch_at`]).
pub const LEVELS: u8 = 3;
/// At most this many rounds; the last one leaves nothing over.
pub const MAX_ROUNDS: u8 = 3;
/// A long speech region is cut within this many frames (10 s) before the 30 s limit.
const SPLIT_SEARCH: usize = 1000;
/// The quiet stretch a long region is cut in (200 ms, in 10 ms frames).
const QUIET: usize = 20;
/// Leftovers shorter than this (frames, 100 ms) aren't decoded.
const MIN_PIECE: usize = 10;
/// The seed of a row's fallback decodes (each row starts from it: the result doesn't depend on
/// the batch or the piece's place in it).
const FALLBACK_SEED: u64 = 0x5eed;

/// The batch to decode at: `admitted` (from the measured memory, [`crate::memory::batch_size`])
/// halved per retry `level`; the last level, one window at a time.
pub fn batch_at(admitted: u8, level: u8) -> u8 {
    if level >= LEVELS { 1 } else { (admitted.max(1) >> level).max(1) }
}

/// A stretch of the speech stream to decode (mel frames, 10 ms each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub start: usize,
    pub end: usize,
    /// A stretch the window loop wouldn't decode on its own (a recovery): its segments must look
    /// like speech ([`is_segment_anomaly`], [`doubtful`]).
    pub recovery: bool,
    /// Whether skipped speech is looked for in it (not in a skipped stretch decoded alone, as
    /// the loop's limited windows).
    pub checkable: bool,
    /// The round it is decoded in (1: the first cut).
    pub round: u8,
}

impl Piece {
    pub(super) fn first(start: usize, end: usize) -> Piece {
        Piece { start, end, recovery: false, checkable: true, round: 1 }
    }

    pub fn len(&self) -> usize {
        self.end.saturating_sub(self.start)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The start of the quietest `QUIET`-frame stretch starting in `lo .. hi` of `levels` (dB per
/// frame), plus half of it: where to cut. Missing levels count as loud.
fn quietest(levels: &[f32], lo: usize, hi: usize) -> usize {
    let mean = |i: usize| (i..i + QUIET).map(|j| f64::from(levels.get(j).copied().unwrap_or(0.0))).sum::<f64>() / QUIET as f64;
    let best = (lo..hi.max(lo + 1)).min_by(|a, b| mean(*a).total_cmp(&mean(*b))).unwrap_or(lo);
    best + QUIET / 2
}

/// Pieces of at most `limit` frames from the speech regions ending at `ends` (frames, in order;
/// the last at `total`): consecutive regions join while they fit, a region that doesn't fit
/// starts a new piece, and a region longer than `limit` is cut at its quietest stretch within
/// the last `SPLIT_SEARCH` frames before the limit (`levels`: dB per frame).
pub fn pieces(ends: &[usize], levels: &[f32], total: usize, limit: usize) -> Vec<(usize, usize)> {
    let limit = limit.max(SPLIT_SEARCH + QUIET + 1);
    let mut out = Vec::new();
    let (mut start, mut prev) = (0usize, 0usize);
    let mut ends: Vec<usize> = ends.iter().map(|e| (*e).min(total)).collect();
    if ends.last().is_none_or(|e| *e < total) {
        ends.push(total);
    }
    for end in ends {
        if end <= prev {
            continue;
        }
        if end - start > limit {
            if prev > start {
                out.push((start, prev));
                start = prev;
            }
            while end - start > limit {
                let at = start + limit;
                let cut = quietest(levels, at - SPLIT_SEARCH, at - QUIET).clamp(start + 1, at);
                out.push((start, cut));
                start = cut;
            }
        }
        prev = end;
    }
    if prev > start {
        out.push((start, prev));
    }
    out
}

/// The pieces of a batched decode of `stream` (its `map` from the VAD, `content` frames), or
/// `None` when the window loop decodes it: one window or less, `batch` ≤ 1, language detection
/// only, or a single piece.
pub fn pieces_for(s: &Settings, stream: &[f32], map: &ChunkMap, content: usize) -> Option<Vec<Piece>> {
    if s.batch <= 1 || s.language_only || content <= WINDOW_FRAMES {
        return None;
    }
    let cut = cut(s, stream, map, content);
    (cut.len() > 1).then(|| cut.into_iter().map(|(a, b)| Piece::first(a, b)).collect())
}

/// The pieces of the stream (frames) whatever the batch: [`pieces_for`]'s cut, and
/// what a split recognition's plan answers and its shares cut again (on the CPU: the same on
/// every card).
pub fn cut(s: &Settings, stream: &[f32], map: &ChunkMap, content: usize) -> Vec<(usize, usize)> {
    if s.vad.is_some() {
        let ends: Vec<usize> = map.ends().iter().map(|e| e / HOP).collect();
        pieces(&ends, &vad::envelope(stream), content, WINDOW_FRAMES)
    } else {
        (0..content).step_by(WINDOW_FRAMES).map(|a| (a, (a + WINDOW_FRAMES).min(content))).collect()
    }
}

/// Stream frames of context a share decodes before its first piece: the first-word
/// rule of the word timing (`align::add_word_timestamps`) compares a segment's first word with the
/// last speech before it at `4 × median`, the median at most 0.7 s: 2.8 s back.
pub const CONTEXT_FRAMES: usize = 280;

/// The first piece a share starting at piece `from` of `cut` decodes for context:
/// back until its pieces cover [`CONTEXT_FRAMES`] of the stream before `from` (or the start).
/// Speech further back gives that rule the same answer as none.
pub fn context_start(cut: &[(usize, usize)], from: usize) -> usize {
    let Some(&(start, _)) = cut.get(from) else { return from };
    let mut k = from;
    while k > 0 && cut.get(k).is_some_and(|p| start.saturating_sub(p.0) < CONTEXT_FRAMES) {
        k -= 1;
    }
    k
}

/// The language token and code of a run: the one asked for, else detected on the
/// first 30 s of speech ([`run`]'s, and a split recognition's plan).
pub fn language(
    r: &Recogniser,
    feats: &Tensor,
    s: &Settings,
    content: usize,
    forced: Option<u32>,
    out: &mut Output,
    timings: Option<&Timings>,
) -> Result<(u32, String), JobError> {
    match forced {
        Some(t) => Ok((t, s.language.clone().unwrap_or_default())),
        None => {
            let cross = {
                let _t = timing::stage(timings, timing::ENCODER);
                let enc = r.model.encoder.forward(&window(feats, 0, WINDOW_FRAMES.min(content))?)?;
                let cross = r.model.decoder.cross_kv(&enc)?;
                settle(timings, feats.device());
                cross
            };
            let probs = detect_language(r, &cross)?;
            let (code, p) = probs.first().copied().ok_or_else(|| JobError::internal("no languages in the tokenizer"))?;
            out.language_probability = p;
            Ok((r.tok.language(code).unwrap_or(r.tok.sot), code.to_string()))
        }
    }
}

/// What a decoded piece left out, for [`follow_up`] (frames).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Outcome {
    /// Where its kept segments (or words) end.
    pub cover: usize,
    /// It ended on a single timestamp (the model says it is done).
    pub single_ending: bool,
    /// Text after its last complete segment was dropped (an unfinished segment).
    pub dropped_text: bool,
    /// Skipped speech ([`skipped_speech`]): decode again from `.0`, until `.1` on its own.
    pub skip: Option<(usize, Option<usize>)>,
}

/// The leftover pieces of `p` (none in the last round): a skipped stretch decoded alone (a
/// recovery that isn't checked again) and the rest of the piece; after an early stop the rest
/// from the last word (a recovery); after an unfinished last segment the rest from where the
/// kept segments end, when that is more than [`EARLY_STOP`] or the dropped segment had text.
pub fn follow_up(p: &Piece, o: &Outcome, last: bool) -> Vec<Piece> {
    if last {
        return Vec::new();
    }
    let next = |start: usize, end: usize, recovery: bool, checkable: bool| Piece { start, end, recovery, checkable, round: p.round.saturating_add(1) };
    let mut v = Vec::new();
    match o.skip {
        Some((resume, Some(until))) => {
            v.push(next(resume, until, true, false));
            v.push(next(until, p.end, false, true));
        }
        Some((resume, None)) => v.push(next(resume, p.end, true, true)),
        None if !o.single_ending && o.cover > p.start => {
            let tail = p.end.saturating_sub(o.cover);
            let early = (EARLY_STOP * FRAMES_PER_SECOND) as usize;
            if tail > early || (o.dropped_text && tail >= MIN_PIECE) {
                v.push(next(o.cover, p.end, p.recovery, true));
            }
        }
        None => {}
    }
    v.retain(|q| q.start >= p.start && q.end <= p.end && q.len() >= MIN_PIECE);
    v
}

/// Decode `pieces` in rounds of batches of `batch`: `step(batch, last)` decodes one batch and
/// returns its leftovers (`last`: in the last round, where it must leave none); the leftovers of
/// a round, in time order, are the next round's pieces. A checkpoint runs before every batch.
/// Returns the rounds it took.
pub fn drive(pieces: Vec<Piece>, batch: usize, job: &Job, step: &mut dyn FnMut(&[Piece], bool) -> Result<Vec<Piece>, JobError>) -> Result<u8, JobError> {
    let mut round = 1u8;
    let mut todo = pieces;
    loop {
        let last = round >= MAX_ROUNDS;
        let mut next = Vec::new();
        for chunk in todo.chunks(batch.max(1)) {
            job.checkpoint()?;
            next.extend(step(chunk, last)?);
        }
        if next.is_empty() || last {
            return Ok(round);
        }
        next.sort_by_key(|p| (p.start, p.end));
        todo = next;
        round = round.saturating_add(1);
    }
}

/// Provisional word timings of `subs` (times from `time_offset`, as [`find_alignment`]'s): each
/// segment's words share its span by their length in characters; a word's probability is the
/// mean of its tokens' (from the decode).
pub fn provisional(subs: &[SubSegment], d: &Decoded, tok: &Tokenizer, language: &str, time_offset: f64) -> Vec<WordTiming> {
    let eot = tok.eot;
    let mut out = Vec::new();
    let mut at = 0usize;
    for sub in subs {
        let lps: Vec<f64> =
            sub.tokens.iter().enumerate().filter(|(_, t)| **t < eot).map(|(k, _)| d.token_logprobs.get(at + k).copied().unwrap_or(f64::NAN)).collect();
        at += sub.tokens.len();
        let mut text: Vec<u32> = sub.tokens.iter().copied().filter(|t| *t < eot).collect();
        if text.is_empty() {
            continue;
        }
        text.push(eot);
        let words: Vec<(String, Vec<u32>)> = tok.split_to_word_tokens(&text, language).into_iter().filter(|(_, t)| t.iter().any(|x| *x < eot)).collect();
        let chars: Vec<usize> = words.iter().map(|(w, _)| w.trim().chars().count().max(1)).collect();
        let total = chars.iter().sum::<usize>().max(1) as f64;
        let span = (sub.end - sub.start).max(0.0);
        let mut t = sub.start - time_offset;
        let mut k = 0usize;
        for ((word, tokens), c) in words.into_iter().zip(chars) {
            let dur = span * c as f64 / total;
            let p: Vec<f64> = lps.get(k..k + tokens.len()).unwrap_or(&[]).iter().map(|l| l.exp()).filter(|p| p.is_finite()).collect();
            k += tokens.len();
            let probability = if p.is_empty() { f64::NAN } else { p.iter().sum::<f64>() / p.len() as f64 };
            out.push(WordTiming { word, tokens, start: t, end: t + dur, probability });
            t += dur;
        }
    }
    out
}

/// `f` on the count of `round` (1-based) in `counts`, added when missing.
fn count(counts: &mut Vec<RoundCount>, round: u8, f: impl FnOnce(&mut RoundCount)) {
    let k = usize::from(round.saturating_sub(1));
    if counts.len() <= k {
        counts.resize(k + 1, RoundCount::default());
    }
    if let Some(c) = counts.get_mut(k) {
        f(c);
    }
}

/// Frames of stream time `t` (seconds).
fn frames(t: f64) -> usize {
    (t * FRAMES_PER_SECOND).round().max(0.0) as usize
}

/// Decode `pieces` of `feats` (the stream's log-mel, `content` frames) in batched rounds (see
/// the module docs) and return the segments in stream time, in time order. `forced`: the
/// language token asked for (else detected on the first 30 s of speech, as the window loop
/// does); `out` gets the language, the batch and the rounds; `cuts`: where the voice detector cut
/// silences out (stream seconds; [`skipped_speech`]). First-round
/// pieces starting before `context_until` (frames) are decoded for the last speech before the
/// rest only: their segments and leftovers are dropped (a split's share; 0: none).
#[allow(clippy::too_many_arguments)]
pub fn run(
    r: &Recogniser,
    feats: &Tensor,
    pieces: Vec<Piece>,
    s: &Settings,
    job: &Job,
    progress: &dyn Fn(f64),
    timings: Option<&Timings>,
    forced: Option<u32>,
    out: &mut Output,
    content: usize,
    cuts: &[f64],
    context_until: usize,
) -> Result<Vec<Segment>, JobError> {
    let device = feats.device();
    let (lang_token, lang_code) = language(r, feats, s, content, forced, out, timings)?;
    out.language = lang_code.clone();
    let text = prompt_text(s, &lang_code);
    let (prompt, sot_index) = decode::prompt_for(&r.tok, lang_token, s.translate, &text, false, r.model.dims.text_ctx);
    let opts = Options { suppress: r.tok.suppressed(s.verbatim), without_timestamps: false, fallback: s.fallback };
    let rules = Rules::new(RuleTokens::of(&r.tok), &opts, r.model.dims.vocab, r.model.decoder.device())?;
    let words = s.word_timestamps;
    let dtw = words && !s.segment_word_times;
    let eot = r.tok.eot;
    let content_f = content.max(1) as f64;
    let mut segments: Vec<Segment> = Vec::new();
    let mut last_speech = 0.0f64;
    // What each round decoded and left over (`Output::round_counts`).
    let mut counts: Vec<RoundCount> = Vec::new();
    let mut step = |chunk: &[Piece], last: bool| -> Result<Vec<Piece>, JobError> {
        let cross = {
            let _t = timing::stage(timings, timing::ENCODER);
            let mels = chunk.iter().map(|p| window(feats, p.start, p.len())).collect::<candle_core::Result<Vec<_>>>()?;
            let enc = r.model.encoder.forward_batch(&Tensor::stack(&mels, 0)?)?;
            let cross = r.model.decoder.cross_kv_batch(&enc)?;
            settle(timings, device);
            cross
        };
        let decoded: Vec<Decoded> = {
            let _t = timing::stage(timings, timing::DECODE);
            // Accurate: each piece's beams are rows of the batch.
            let rows = match s.beam {
                Some(o) => super::beam::search_batch(&r.model, &cross, &prompt, sot_index, &rules, r.tok.no_speech, o, job)?,
                None => decode::greedy_batch(&r.model, &cross, &prompt, sot_index, &rules, r.tok.no_speech, job)?,
            };
            let mut v = Vec::with_capacity(rows.len());
            for (i, row) in rows.into_iter().enumerate() {
                let first = row.decoded(&r.tok);
                let alone = cross.row(i)?;
                v.push(decode::fallback_after(Some(first), &r.model, &alone, &r.tok, &prompt, sot_index, &opts, &rules, &mut Rng::new(FALLBACK_SEED), job)?);
            }
            v
        };
        let mut leftovers = Vec::new();
        for (i, (p, d)) in chunk.iter().zip(decoded).enumerate() {
            // A context piece: its words only move `last_speech`.
            let context = p.round == 1 && p.start < context_until;
            let time_offset = p.start as f64 / FRAMES_PER_SECOND;
            let size = p.len();
            let duration = size as f64 / FRAMES_PER_SECOND;
            count(&mut counts, p.round, |c| c.pieces = c.pieces.saturating_add(1));
            if p.round > 1 {
                // A leftover starts after the words before it.
                last_speech = time_offset;
            }
            if p.round == 1 {
                progress(0.9 * p.end as f64 / content_f);
            }
            if d.no_speech_prob > decode::NO_SPEECH_THRESHOLD && d.avg_logprob <= decode::LOGPROB_THRESHOLD {
                if p.recovery {
                    count(&mut counts, p.round, |c| c.empty_recoveries = c.empty_recoveries.saturating_add(1));
                }
                continue;
            }
            let (mut subs, next, single_ending) = split_by_timestamps(r.tok.timestamp_begin, &d.tokens, time_offset, size, duration, p.start);
            // A piece is padded to 30 s like the loop's last window, but speech follows it: no
            // segment runs past its end into the next piece.
            for x in &mut subs {
                x.end = x.end.min(time_offset + duration);
                x.start = x.start.min(x.end);
            }
            let kept: usize = subs.iter().map(|x| x.tokens.len()).sum();
            let dropped_text = d.tokens.get(kept..).is_some_and(|t| t.iter().any(|t| *t < eot));
            if words {
                let alignment = if dtw {
                    let text: Vec<u32> = subs.iter().flat_map(|x| x.tokens.iter().copied().filter(|t| *t < eot)).collect();
                    let sot = r.tok.sot_sequence_for(lang_token, s.translate);
                    let alone = cross.row(i)?;
                    let _t = timing::stage(timings, timing::DTW);
                    find_alignment(&r.model, &alone, &r.tok, &sot, &text, size, r.variant.alignment_heads, word_language(s, &lang_code), job)?
                } else {
                    provisional(&subs, &d, &r.tok, word_language(s, &lang_code), time_offset)
                };
                last_speech = add_word_timestamps(&mut subs, alignment, eot, time_offset, last_speech);
                super::align::join_unspaced_words(&mut subs, word_language(s, &lang_code));
                if p.recovery {
                    subs.retain(|x| !is_segment_anomaly(&x.words) && !doubtful(&x.words));
                }
            }
            let mut cover = next;
            if words
                && !single_ending
                && let Some(end) = last_end(&subs)
                && end > time_offset
            {
                cover = frames(end);
            }
            if words && let Some(end) = last_end(&subs) {
                last_speech = end;
            }
            let mut skip = None;
            if s.vad.is_some()
                && words
                && p.checkable
                && !last
                && let Some(k) = skipped_speech(&mut subs, time_offset, time_offset + duration, single_ending, cuts)
            {
                skip = Some((frames(k.resume), k.until.map(frames)));
                last_speech = last_end(&subs).unwrap_or(k.resume);
                count(&mut counts, p.round, |c| if k.until.is_some() { c.skips = c.skips.saturating_add(1) } else { c.early = c.early.saturating_add(1) });
            }
            if context {
                continue;
            }
            leftovers.extend(follow_up(p, &Outcome { cover, single_ending, dropped_text, skip }, last));
            let before = segments.len();
            for sub in subs {
                let text = r.tok.decode(&sub.tokens);
                if sub.start == sub.end || text.trim().is_empty() {
                    continue;
                }
                segments.push(Segment {
                    start: sub.start,
                    end: sub.end,
                    text,
                    tokens: sub.tokens,
                    avg_logprob: d.avg_logprob,
                    compression: d.compression,
                    no_speech: d.no_speech_prob,
                    temperature: d.temperature,
                    words: sub.words,
                });
            }
            if p.recovery && segments.len() == before {
                count(&mut counts, p.round, |c| c.empty_recoveries = c.empty_recoveries.saturating_add(1));
            }
        }
        if let Some(round) = chunk.first().map(|p| p.round).filter(|r| *r > 1) {
            progress(0.9 + 0.03 * f64::from(round));
        }
        Ok(leftovers)
    };
    let batch = s.batch.max(1);
    let rounds = drive(pieces, batch, job, &mut step)?;
    out.batch = batch;
    out.rounds = rounds;
    out.round_counts = counts;
    segments.sort_by(|a, b| a.start.total_cmp(&b.start));
    Ok(segments)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use effectcraft_ml_protocol::{Class, Command, Message, Sched};

    use super::*;
    use crate::config::Config;
    use crate::speech::whisper::align::Word;

    const SECOND: usize = 100;

    /// Ends of regions `secs` long, back to back (frames).
    fn ends(secs: &[f64]) -> Vec<usize> {
        let mut at = 0usize;
        secs.iter()
            .map(|s| {
                at += (s * SECOND as f64).round() as usize;
                at
            })
            .collect()
    }

    #[test]
    fn pieces_split_at_silences() {
        // 10 s, 15 s, 10 s, 4 s of speech: the third region would pass 30 s, so a new piece.
        let e = ends(&[10.0, 15.0, 10.0, 4.0]);
        let total = *e.last().unwrap();
        let p = pieces(&e, &[], total, WINDOW_FRAMES);
        assert_eq!(p, vec![(0, 2500), (2500, 3900)]);
        // Every piece starts where a region starts.
        for (a, _) in &p {
            assert!(*a == 0 || e.contains(a), "{a}");
        }
    }

    #[test]
    fn pieces_never_pass_thirty_seconds() {
        let mut rng = decode::Rng::new(0x0760);
        for _ in 0..200 {
            let n = 1 + (rng.next_f64() * 40.0) as usize;
            let secs: Vec<f64> = (0..n).map(|_| 0.2 + rng.next_f64() * 70.0).collect();
            let e = ends(&secs);
            let total = *e.last().unwrap();
            let levels: Vec<f32> = (0..total).map(|_| -60.0 + 40.0 * rng.next_f64() as f32).collect();
            let p = pieces(&e, &levels, total, WINDOW_FRAMES);
            assert_eq!(p.first().map(|x| x.0), Some(0));
            assert_eq!(p.last().map(|x| x.1), Some(total));
            for w in p.windows(2) {
                assert_eq!(w[0].1, w[1].0, "pieces are contiguous");
            }
            for (a, b) in &p {
                assert!(b > a && b - a <= WINDOW_FRAMES, "a piece of {} frames", b - a);
            }
        }
    }

    #[test]
    fn a_long_run_splits_at_its_quietest_point() {
        // One 50 s region, quiet 24.0 – 24.2 s and 41.0 – 41.2 s.
        let total = 50 * SECOND;
        let mut levels = vec![-20.0f32; total];
        for f in [2400..2420, 4100..4120] {
            levels[f].fill(-70.0);
        }
        let p = pieces(&[total], &levels, total, WINDOW_FRAMES);
        assert_eq!(p, vec![(0, 2410), (2410, total)]);
        // Nothing quiet: the cut still lands within the last 10 s before the limit.
        let p = pieces(&[total], &vec![-20.0; total], total, WINDOW_FRAMES);
        assert!(p[0].1 >= 2000 && p[0].1 <= 3000, "{p:?}");
        // 80 s without a quiet spot: cut 20.1 s in each time (the first of the equal stretches).
        let total = 80 * SECOND;
        let p = pieces(&[total], &vec![-20.0; total], total, WINDOW_FRAMES);
        assert_eq!(p, vec![(0, 2010), (2010, 4020), (4020, 6030), (6030, total)]);
        assert!(p.iter().all(|(a, b)| b - a <= WINDOW_FRAMES));
    }

    #[test]
    fn the_batch_halves_per_level() {
        assert_eq!([0, 1, 2, 3, 4].map(|l| batch_at(8, l)), [8, 4, 2, 1, 1]);
        assert_eq!([0, 1, 2, 3].map(|l| batch_at(4, l)), [4, 2, 1, 1]);
        assert_eq!(batch_at(0, 0), 1);
    }

    /// A piece the window loop's settings decode in rounds; short speech, `batch` 1 and language
    /// detection don't.
    #[test]
    fn only_long_speech_at_a_batch_is_cut() {
        let content = 70 * SECOND;
        let stream = vec![0.1f32; content * HOP];
        let map = ChunkMap::new(&[(0, content * HOP)]);
        let s = Settings { batch: 4, vad: Some(vad::VadOptions::default()), word_timestamps: true, ..Settings::default() };
        let p = pieces_for(&s, &stream, &map, content).expect("pieces");
        assert_eq!(p.len(), 3);
        assert!(p.iter().all(|x| x.round == 1 && x.checkable && !x.recovery));
        assert_eq!(pieces_for(&Settings { batch: 1, ..s.clone() }, &stream, &map, content), None);
        assert_eq!(pieces_for(&Settings { language_only: true, ..s.clone() }, &stream, &map, content), None);
        assert_eq!(pieces_for(&s, &stream, &map, WINDOW_FRAMES), None);
        // Without the VAD: every 30 s.
        let p = pieces_for(&Settings { vad: None, ..s }, &stream, &map, content).expect("pieces");
        assert_eq!(p.iter().map(|x| (x.start, x.end)).collect::<Vec<_>>(), vec![(0, 3000), (3000, 6000), (6000, 7000)]);
    }

    fn piece(start: usize, end: usize) -> Piece {
        Piece::first(start, end)
    }

    /// A round's count is made when it is first counted, rounds stay apart.
    #[test]
    fn rounds_are_counted_apart() {
        let mut counts = Vec::new();
        count(&mut counts, 2, |c| c.skips = c.skips.saturating_add(1));
        count(&mut counts, 1, |c| c.pieces = c.pieces.saturating_add(1));
        count(&mut counts, 2, |c| c.skips = c.skips.saturating_add(1));
        assert_eq!(counts, vec![RoundCount { pieces: 1, ..RoundCount::default() }, RoundCount { skips: 2, ..RoundCount::default() }]);
    }

    #[test]
    fn follow_ups_cover_what_a_piece_left() {
        let p = piece(1000, 4000);
        // Skipped speech: the stretch alone (not checked again), then the rest of the piece.
        let o = Outcome { cover: 2000, skip: Some((1500, Some(2600))), ..Outcome::default() };
        let v = follow_up(&p, &o, false);
        assert_eq!(
            v,
            vec![
                Piece { start: 1500, end: 2600, recovery: true, checkable: false, round: 2 },
                Piece { start: 2600, end: 4000, recovery: false, checkable: true, round: 2 }
            ]
        );
        // An early stop: the rest from the last word, as a recovery.
        let v = follow_up(&p, &Outcome { cover: 4000, single_ending: true, skip: Some((3100, None)), ..Outcome::default() }, false);
        assert_eq!(v, vec![Piece { start: 3100, end: 4000, recovery: true, checkable: true, round: 2 }]);
        // An unfinished last segment: from where the kept ones end, past a second, or with text.
        let tail = |cover: usize, dropped_text: bool| follow_up(&p, &Outcome { cover, dropped_text, ..Outcome::default() }, false);
        assert_eq!(tail(2500, false).iter().map(|q| (q.start, q.end, q.recovery)).collect::<Vec<_>>(), vec![(2500, 4000, false)]);
        assert!(tail(3950, false).is_empty());
        assert_eq!(tail(3950, true).len(), 1);
        assert!(tail(3995, true).is_empty(), "under 100 ms");
        assert!(tail(1000, false).is_empty(), "no progress: moves on");
        // Done: nothing. The last round: nothing.
        assert!(follow_up(&p, &Outcome { cover: 4000, single_ending: true, ..Outcome::default() }, false).is_empty());
        assert!(follow_up(&p, &o, true).is_empty());
    }

    /// `engine` running job 1 (a long `recognise`, as the queue's thread would).
    fn long_job(e: &crate::engine::Engine) -> Arc<Job> {
        let cmd = |l: &str| match Message::parse(l) {
            Ok(Message::Request(r)) => r.command,
            other => panic!("{other:?}"),
        };
        let job = e.register(1).unwrap();
        assert!(e.sched.push(job.clone(), cmd(r#"{"id":1,"cmd":"recognise","audio":"a.wav"}"#), None, Instant::now()).is_ok());
        assert!(matches!(e.sched.next(Duration::ZERO), crate::sched::Next::Job(j, _) if j.id == 1));
        job
    }

    fn frame_cmd() -> Command {
        match Message::parse(r#"{"id":2,"cmd":"upscale","input":"f.bin","width":4,"height":4,"out":"o.bin"}"#) {
            Ok(Message::Request(r)) => r.command,
            other => panic!("{other:?}"),
        }
    }

    /// A fake decoder that hears words only in the first half of each piece: round 2 decodes the
    /// second half (an early stop), round 3 the last quarter, and then it stops.
    #[test]
    fn leftovers_come_from_skipped_speech() {
        let (e, _) = crate::testutil::engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let seen: Mutex<Vec<Vec<(usize, usize, u8)>>> = Mutex::default();
        let mut step = |chunk: &[Piece], last: bool| -> Result<Vec<Piece>, JobError> {
            seen.lock().unwrap().push(chunk.iter().map(|p| (p.start, p.end, p.round)).collect());
            let mut out = Vec::new();
            for p in chunk {
                let t0 = p.start as f64 / FRAMES_PER_SECOND;
                let mid = (p.start + p.len() / 2) as f64 / FRAMES_PER_SECOND;
                let w = |a: f64, b: f64| Word { word: " w".into(), start: a, end: b, probability: 0.9 };
                // Half-second words (a longer one counts as hiding speech).
                let n = ((mid - t0) / 0.5).ceil() as usize;
                let words = (0..n).map(|i| w(t0 + 0.5 * i as f64, (t0 + 0.5 * (i + 1) as f64).min(mid))).collect();
                let mut subs = vec![SubSegment { start: t0, end: mid, tokens: vec![1], words }];
                let end = p.end as f64 / FRAMES_PER_SECOND;
                let skip = if last { None } else { skipped_speech(&mut subs, t0, end, true, &[]).map(|k| (frames(k.resume), k.until.map(frames))) };
                out.extend(follow_up(p, &Outcome { cover: p.end, single_ending: true, dropped_text: false, skip }, last));
            }
            Ok(out)
        };
        let rounds = drive(vec![piece(0, 3000), piece(3000, 5000)], 4, &job, &mut step).unwrap();
        assert_eq!(rounds, 3);
        let seen = seen.into_inner().unwrap();
        assert_eq!(seen[0], vec![(0, 3000, 1), (3000, 5000, 1)]);
        assert_eq!(seen[1], vec![(1500, 3000, 2), (4000, 5000, 2)], "the second halves");
        assert_eq!(seen[2], vec![(2250, 3000, 3), (4500, 5000, 3)]);
        assert_eq!(seen.len(), 3);
        // The window loop's own test of the same rule still holds (`skipped_speech_is_decoded_on_its_own`).
    }

    /// A fake decoder that does what Accurate did on the 20-minute file: at the
    /// start of a piece that isn't a recovery it leaves out the end of one voice when another
    /// follows, and the alignment puts the next voice's first word inside the stretch it left out
    /// (0.8 s after the piece start, 1.8 s before the next word: each gap under the skip gap). The
    /// skip is found, the stretch is decoded alone up to the voice detector's cut and the rest
    /// again: every word is kept, once, in two rounds.
    #[test]
    fn speech_skipped_at_a_piece_start_is_decoded_again() {
        let (e, _) = crate::testutil::engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        // (word, start, end, the second voice) in stream seconds; the detector cut at 2.6 s.
        let truth = [
            (" rend", 0.2, 0.6, true),
            (" it", 0.6, 0.8, true),
            (" to", 0.8, 1.1, true),
            (" tatters.", 1.1, 1.7, true),
            (" Mr.", 2.8, 3.2, false),
            (" Quilter", 3.3, 3.7, false),
            (" is", 3.7, 3.9, false),
            (" the", 3.9, 4.0, false),
            (" apostle", 4.0, 4.5, false),
        ];
        let cuts = [2.6, 5.0];
        let kept: Mutex<Vec<(String, f64)>> = Mutex::default();
        let seen: Mutex<Vec<(usize, usize, bool)>> = Mutex::default();
        let mut step = |chunk: &[Piece], last: bool| -> Result<Vec<Piece>, JobError> {
            let mut out = Vec::new();
            for p in chunk {
                seen.lock().unwrap().push((p.start, p.end, p.recovery));
                let (t0, t1) = (p.start as f64 / FRAMES_PER_SECOND, p.end as f64 / FRAMES_PER_SECOND);
                let heard: Vec<_> = truth.iter().filter(|w| w.1 >= t0 - 1e-9 && w.2 <= t1 + 1e-9).collect();
                let skips = !p.recovery && heard.first().is_some_and(|w| w.3) && heard.iter().any(|w| !w.3);
                let mut words: Vec<Word> =
                    heard.iter().filter(|w| !(skips && w.3)).map(|w| Word { word: w.0.into(), start: w.1, end: w.2, probability: 0.9 }).collect();
                if skips && let Some(first) = words.first_mut() {
                    (first.start, first.end) = (t0 + 0.8, t0 + 1.4);
                }
                let mut subs = vec![SubSegment { start: t0, end: t1, tokens: vec![1], words }];
                let skip =
                    if p.checkable && !last { skipped_speech(&mut subs, t0, t1, true, &cuts).map(|k| (frames(k.resume), k.until.map(frames))) } else { None };
                kept.lock().unwrap().extend(subs.iter().flat_map(|s| s.words.iter().map(|w| (w.word.clone(), w.start))));
                out.extend(follow_up(p, &Outcome { cover: p.end, single_ending: true, dropped_text: false, skip }, last));
            }
            Ok(out)
        };
        assert_eq!(drive(vec![piece(0, 500)], 4, &job, &mut step).unwrap(), 2);
        assert_eq!(seen.into_inner().unwrap(), vec![(0, 500, false), (0, 260, true), (260, 500, false)]);
        let mut kept = kept.into_inner().unwrap();
        kept.sort_by(|a, b| a.1.total_cmp(&b.1));
        assert_eq!(kept.iter().map(|w| w.0.as_str()).collect::<Vec<_>>(), truth.iter().map(|w| w.0).collect::<Vec<_>>());
        assert!(kept.iter().zip(&truth).all(|(k, t)| k.1 == t.1), "every word at its own time: {kept:?}");
    }

    /// A stretch the voice detector calls speech that has no words in any
    /// decode (music inside a segment). it is no skip any more (it cost one
    /// recovery and the rest of the piece): one round, every word kept once.
    #[test]
    fn wordless_noise_inside_a_segment_costs_no_recovery() {
        let (e, _) = crate::testutil::engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let truth = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (5.0, 5.4), (5.4, 5.9), (6.0, 6.5)];
        let kept: Mutex<Vec<f64>> = Mutex::default();
        let seen: Mutex<Vec<(usize, usize, bool)>> = Mutex::default();
        let mut step = |chunk: &[Piece], last: bool| -> Result<Vec<Piece>, JobError> {
            let mut out = Vec::new();
            for p in chunk {
                seen.lock().unwrap().push((p.start, p.end, p.recovery));
                let (t0, t1) = (p.start as f64 / FRAMES_PER_SECOND, p.end as f64 / FRAMES_PER_SECOND);
                let words: Vec<Word> = truth
                    .iter()
                    .filter(|w| w.0 >= t0 - 1e-9 && w.1 <= t1 + 1e-9)
                    .map(|w| Word { word: " w".into(), start: w.0, end: w.1, probability: 0.9 })
                    .collect();
                let mut subs = vec![SubSegment { start: t0, end: t1, tokens: vec![1], words }];
                let skip =
                    if p.checkable && !last { skipped_speech(&mut subs, t0, t1, true, &[7.0]).map(|k| (frames(k.resume), k.until.map(frames))) } else { None };
                kept.lock().unwrap().extend(subs.iter().flat_map(|s| s.words.iter().map(|w| w.start)));
                out.extend(follow_up(p, &Outcome { cover: p.end, single_ending: true, dropped_text: false, skip }, last));
            }
            Ok(out)
        };
        assert_eq!(drive(vec![piece(0, 700)], 4, &job, &mut step).unwrap(), 1);
        assert_eq!(seen.into_inner().unwrap(), vec![(0, 700, false)]);
        let mut kept = kept.into_inner().unwrap();
        kept.sort_by(f64::total_cmp);
        assert_eq!(kept, truth.iter().map(|w| w.0).collect::<Vec<_>>());
    }

    /// The guarantee where a wordless stretch still is a skip
    /// (between two segments): it costs one recovery and the rest of the piece, decoded once
    /// each; every word is kept once and the rounds end.
    #[test]
    fn wordless_noise_between_segments_costs_one_recovery() {
        let (e, _) = crate::testutil::engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let truth = [(0.2, 0.6), (0.6, 1.0), (1.0, 1.5), (1.5, 2.0), (5.0, 5.4), (5.4, 5.9), (6.0, 6.5)];
        let kept: Mutex<Vec<f64>> = Mutex::default();
        let seen: Mutex<Vec<(usize, usize, bool)>> = Mutex::default();
        let mut step = |chunk: &[Piece], last: bool| -> Result<Vec<Piece>, JobError> {
            let mut out = Vec::new();
            for p in chunk {
                seen.lock().unwrap().push((p.start, p.end, p.recovery));
                let (t0, t1) = (p.start as f64 / FRAMES_PER_SECOND, p.end as f64 / FRAMES_PER_SECOND);
                // A segment ends where the next word is more than a second away.
                let mut subs: Vec<SubSegment> = Vec::new();
                for w in truth.iter().filter(|w| w.0 >= t0 - 1e-9 && w.1 <= t1 + 1e-9) {
                    let word = Word { word: " w".into(), start: w.0, end: w.1, probability: 0.9 };
                    match subs.last_mut() {
                        Some(s) if w.0 - s.end <= 1.0 => {
                            s.end = w.1;
                            s.words.push(word);
                        }
                        _ => subs.push(SubSegment { start: w.0, end: w.1, tokens: vec![1], words: vec![word] }),
                    }
                }
                let skip =
                    if p.checkable && !last { skipped_speech(&mut subs, t0, t1, true, &[7.0]).map(|k| (frames(k.resume), k.until.map(frames))) } else { None };
                kept.lock().unwrap().extend(subs.iter().flat_map(|s| s.words.iter().map(|w| w.start)));
                out.extend(follow_up(p, &Outcome { cover: p.end, single_ending: true, dropped_text: false, skip }, last));
            }
            Ok(out)
        };
        assert_eq!(drive(vec![piece(0, 700)], 4, &job, &mut step).unwrap(), 2);
        assert_eq!(seen.into_inner().unwrap(), vec![(0, 700, false), (200, 500, true), (500, 700, false)]);
        let mut kept = kept.into_inner().unwrap();
        kept.sort_by(f64::total_cmp);
        assert_eq!(kept, truth.iter().map(|w| w.0).collect::<Vec<_>>());
    }

    #[test]
    fn rounds_stop_after_three() {
        let (e, _) = crate::testutil::engine(Config::default(), vec![]);
        let job = e.register(1).unwrap();
        let mut calls = Vec::new();
        let mut step = |chunk: &[Piece], last: bool| -> Result<Vec<Piece>, JobError> {
            calls.push((chunk.len(), last));
            // Always something left (it must be ignored in the last round).
            Ok(chunk.iter().map(|p| Piece { round: p.round + 1, ..*p }).collect())
        };
        assert_eq!(drive((0..5).map(|i| piece(i * 3000, i * 3000 + 3000)).collect(), 2, &job, &mut step).unwrap(), 3);
        assert_eq!(calls, vec![(2, false), (2, false), (1, false), (2, false), (2, false), (1, false), (2, true), (2, true), (1, true)]);
        // Nothing left after the first round: one round.
        let mut step = |_: &[Piece], _: bool| -> Result<Vec<Piece>, JobError> { Ok(Vec::new()) };
        assert_eq!(drive(vec![piece(0, 3000)], 8, &job, &mut step).unwrap(), 1);
        // A cancelled job stops at the next batch.
        e.cancel(1);
        assert_eq!(drive(vec![piece(0, 3000)], 8, &job, &mut step), Err(JobError::Cancelled));
    }

    /// A viewer frame queued during a four-batch recognise runs nested before the second batch
    /// (the checkpoint between batches), and no model lock is held there.
    #[test]
    fn recognise_yields_between_batches() {
        let (e, buf) = crate::testutil::engine(Config::default(), vec![]);
        let outer = long_job(&e);
        let viewer = Some(Sched { class: Class::Viewer, rank: 0, editor_cap: None });
        let finals = |buf: &crate::testutil::Buf| buf.events().iter().filter(|x| x.id() == Some(2) && x.is_final()).count();
        let mut batches = 0;
        let mut frame_done_at = None;
        let mut step = |_: &[Piece], _: bool| -> Result<Vec<Piece>, JobError> {
            batches += 1;
            if batches == 1 {
                assert!(e.sched.push(e.register(2).unwrap(), frame_cmd(), viewer, Instant::now()).is_ok());
                assert_eq!(finals(&buf), 0);
            } else if frame_done_at.is_none() && finals(&buf) == 1 {
                frame_done_at = Some(batches);
            }
            Ok(Vec::new())
        };
        let pieces: Vec<Piece> = (0..16).map(|i| piece(i * 3000, i * 3000 + 3000)).collect();
        assert_eq!(drive(pieces, 4, &outer, &mut step).unwrap(), 1);
        assert_eq!(batches, 4);
        assert_eq!(frame_done_at, Some(2), "the frame ran before the second batch");
        assert_eq!(e.lock_violations(), 0);
        assert_eq!(e.sched.running_job().map(|(id, _)| id), Some(1), "the long job runs again");
    }
}

/// A split recognition's share context.
#[cfg(test)]
mod tests_split {
    use super::*;

    /// A share decodes the pieces before it back to 2.8 s of stream (or the start); none from 0.
    #[test]
    fn a_share_takes_context_back_to_the_first_word_rule() {
        let cut = vec![(0, 3000), (3000, 3100), (3100, 3200), (3200, 3300), (3300, 6000)];
        assert_eq!(context_start(&cut, 0), 0, "the first share has none");
        assert_eq!(context_start(&cut, 1), 0, "a long piece before covers it");
        assert_eq!(context_start(&cut, 4), 1, "three short ones cover 3 s");
        let shortish = vec![(0, 100), (100, 500), (500, 900)];
        assert_eq!(context_start(&shortish, 2), 1, "4 s before");
        assert_eq!(context_start(&shortish, 9), 9, "out of range: nothing");
        assert_eq!(CONTEXT_FRAMES, 280);
    }
}

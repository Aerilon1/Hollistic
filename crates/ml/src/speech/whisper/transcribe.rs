//! The window loop (faster-whisper's `generate_segments`, without conditioning on the previous
//! text): the speech stream's log-mel is cut into 30 s windows; each is encoded, decoded with
//! the prompt and the temperature fallback, split into segments at its timestamp tokens and,
//! with word timing, aligned; the next window starts where the last complete segment (or the
//! last word) ended. Times are then mapped from the speech stream back to the audio.

use candle_core::{DType, Tensor};

use crate::engine::{Job, JobError};
use crate::speech::timing::{self, Timings};

use super::Recogniser;
use super::align::{APPEND_PUNCTUATION, PREPEND_PUNCTUATION, SubSegment, Word, add_word_timestamps, find_alignment};
use super::decode::{self, Options, Rng};
use super::mel::{HOP, Mel, RATE, WINDOW_FRAMES};
use super::model::{Cache, CrossKv, row, softmax};
use super::rules::{RuleTokens, Rules};
use super::vad::{self, ChunkMap, VadOptions};

/// Seconds per timestamp token.
const TIME_PRECISION: f64 = 0.02;
/// Mel frames per timestamp token.
const INPUT_STRIDE: usize = 2;
pub(super) const FRAMES_PER_SECOND: f64 = (RATE / HOP) as f64;
/// The style hint for English: without one, turbo drops punctuation and capitals after the first
/// window (the prompt is sent with every window).
pub const HINT_EN: &str = "Hello, and welcome. I think so, yes.";
/// The style hint of verbatim mode: coaxes the model into writing fillers and repetitions.
pub const HINT_VERBATIM: &str = "Umm, let me think like, hmm... Okay, here's what I'm, like, thinking.";
/// Unheard speech at the end of a window that stopped early, past which the window is decoded
/// again from its last word (seconds).
pub(super) const EARLY_STOP: f64 = 1.0;
/// Speech without words between two segments of a window, past which the window is decoded
/// again from the last word before it (seconds; the VAD leaves pauses of at most ~0.7 s).
pub(super) const SKIP_GAP: f64 = 2.0;
/// A word longer than this counts from this long before its end in the
/// skipped-speech test (seconds): the alignment stretches a word over speech the model left out.
const LONG_WORD: f64 = 1.0;
/// A word with more than this before and after it is a lone word in the
/// skipped-speech test (seconds; the VAD leaves pauses of up to ~0.4 s where it cut).
const PAUSE: f64 = 0.5;
/// The mean word probability a segment of a recovery window needs (the
/// reference would not have decoded that stretch at all, so the bar is high.
const RECOVERY_MIN_CONF: f64 = 0.6;
/// Less speech than this is not decoded.
const MIN_SPEECH_SAMPLES: usize = RATE / 10;

/// What to decode and how.
#[derive(Clone, Debug, Default)]
pub struct Settings {
    /// ISO code; `None` detects it from the first window.
    pub language: Option<String>,
    pub hotwords: Vec<String>,
    pub verbatim: bool,
    /// The style hint; `None`: by language (and verbatim).
    pub hint: Option<String>,
    pub word_timestamps: bool,
    pub fallback: bool,
    pub vad: Option<VadOptions>,
    /// Stop after the first window's language detection (no words).
    pub language_only: bool,
    /// Windows decoded at a time on long speech (`rounds`); 0 or 1: the window
    /// loop below.
    pub batch: usize,
    /// With word timestamps, the batched rounds give words provisional times
    /// spread over their segment instead of aligning them (the host aligns them anyway).
    pub segment_word_times: bool,
    /// Accurate: the temperature-0 decode is a beam search (`None`: greedy, Fast).
    pub beam: Option<super::beam::BeamOptions>,
    /// The speech regions the neural detector found (`super::silero`); `None`:
    /// the energy detector's (when `vad` is set).
    pub regions: Option<Vec<(usize, usize)>>,
    /// Decode with the `<|translate|>` task (English words).
    pub translate: bool,
    /// A split recognition's plan: the voice detection, the pieces and the
    /// language, nothing decoded ([`Output::pieces`]).
    pub plan: bool,
    /// One card's share of a split recognition: pieces `from .. to` of the cut
    /// (with the context before them, `rounds::context_start`).
    pub share: Option<(usize, usize)>,
}

/// One recognised segment (seconds in the original audio).
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
    pub tokens: Vec<u32>,
    pub avg_logprob: f64,
    pub compression: f64,
    pub no_speech: f64,
    pub temperature: f64,
    pub words: Vec<Word>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Output {
    pub language: String,
    pub language_probability: f64,
    pub segments: Vec<Segment>,
    /// Seconds of audio.
    pub duration: f64,
    /// Seconds the VAD kept.
    pub speech: f64,
    /// The windows decoded at a time (0: the window loop) and the rounds the
    /// batched decode took.
    pub batch: usize,
    pub rounds: u8,
    /// What each round of the batched decode decoded and left over (one entry
    /// per round; empty for the window loop).
    pub round_counts: Vec<RoundCount>,
    /// A plan's pieces (stream frames) and the neural detector's regions it cut
    /// them from (samples; `None`: the energy detector's, which every card computes the same).
    pub pieces: Vec<(usize, usize)>,
    pub regions: Option<Vec<(usize, usize)>>,
}

/// One round of the batched decode: the pieces it decoded and the leftovers its
/// skipped-speech test asked for ([`skipped_speech`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundCount {
    /// Pieces decoded.
    pub pieces: u32,
    /// Skipped stretches found (each a recovery piece plus the rest of its piece again).
    pub skips: u32,
    /// Early stops found (the rest of the piece again, from its last word).
    pub early: u32,
    /// Recovery pieces decoded that kept no words: a skipped stretch that found nothing to
    /// recover, or the rest of a piece after an early stop (both are recoveries).
    pub empty_recoveries: u32,
}

/// The language probabilities of a window, most likely first.
pub fn detect_language(r: &Recogniser, cross: &CrossKv) -> Result<Vec<(&'static str, f64)>, JobError> {
    let out = r.model.decoder.forward(&[r.tok.sot], cross, &mut Cache::default(), &[])?;
    let logits = row(&r.model.decoder.logits(&out.hidden)?, 0)?;
    let lang_logits: Vec<f32> = r.tok.languages.iter().map(|(_, t)| logits.get(*t as usize).copied().unwrap_or(f32::NEG_INFINITY)).collect();
    let p = softmax(&lang_logits);
    let mut v: Vec<(&'static str, f64)> = r.tok.languages.iter().map(|(c, _)| *c).zip(p).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1));
    Ok(v)
}

/// The prompt's text: the hotwords and the style hint.
pub fn prompt_text(s: &Settings, language: &str) -> String {
    let hint = match &s.hint {
        Some(h) => h.as_str(),
        None if s.verbatim => HINT_VERBATIM,
        // A translation is written in English.
        None if language == "en" || s.translate => HINT_EN,
        None => "",
    };
    s.hotwords.iter().map(|h| h.trim()).filter(|h| !h.is_empty()).chain(std::iter::once(hint)).collect::<Vec<_>>().join(" ").trim().to_string()
}

/// The language the decoded words are split in: a translation's are English
/// (split at spaces), not the spoken language's (Japanese or Chinese would split them per token).
pub fn word_language<'a>(s: &Settings, language: &'a str) -> &'a str {
    if s.translate { "en" } else { language }
}

/// A window's tokens split at its timestamps (faster-whisper's `_split_segments_by_timestamps`):
/// the segments, the next seek and whether the window ended on a single timestamp.
pub fn split_by_timestamps(
    timestamp_begin: u32,
    tokens: &[u32],
    time_offset: f64,
    segment_size: usize,
    segment_duration: f64,
    seek: usize,
) -> (Vec<SubSegment>, usize, bool) {
    let is_ts = |t: u32| t >= timestamp_begin;
    let n = tokens.len();
    let single_ending = n >= 2 && !tokens.get(n - 2).copied().is_some_and(is_ts) && tokens.last().copied().is_some_and(is_ts);
    let consecutive: Vec<usize> = (1..n).filter(|&i| tokens.get(i).copied().is_some_and(is_ts) && tokens.get(i - 1).copied().is_some_and(is_ts)).collect();
    let pos = |t: u32| f64::from(t.saturating_sub(timestamp_begin));
    let mut subs = Vec::new();
    if !consecutive.is_empty() {
        let mut slices = consecutive;
        if single_ending {
            slices.push(n);
        }
        let mut last = 0usize;
        for cur in slices {
            let sliced = tokens.get(last..cur).unwrap_or(&[]);
            let (Some(&a), Some(&b)) = (sliced.first(), sliced.last()) else { continue };
            subs.push(SubSegment {
                start: time_offset + pos(a) * TIME_PRECISION,
                end: time_offset + pos(b) * TIME_PRECISION,
                tokens: sliced.to_vec(),
                words: Vec::new(),
            });
            last = cur;
        }
        let seek = if single_ending {
            seek + segment_size
        } else {
            let last_ts = last.checked_sub(1).and_then(|i| tokens.get(i)).copied().unwrap_or(timestamp_begin);
            seek + pos(last_ts) as usize * INPUT_STRIDE
        };
        (subs, seek, single_ending)
    } else {
        let mut duration = segment_duration;
        if let Some(&last) = tokens.iter().rev().find(|t| is_ts(**t))
            && last != timestamp_begin
        {
            duration = pos(last) * TIME_PRECISION;
        }
        subs.push(SubSegment { start: time_offset, end: time_offset + duration, tokens: tokens.to_vec(), words: Vec::new() });
        (subs, seek + segment_size, single_ending)
    }
}

/// Where to go on after a window in which the model skipped speech.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skip {
    /// The next window starts here (stream seconds).
    pub resume: f64,
    /// And, when set, ends here: the skipped stretch is decoded on its own.
    pub until: Option<f64>,
}

/// Where the model skipped speech in a window (see the loop): a stretch of more than
/// [`SKIP_GAP`] without words before a word (the segments from the one holding it on are
/// dropped, and the stretch is decoded on its own next), or a window that stopped more than
/// [`EARLY_STOP`] before its end (the next window starts after its last word).
///
/// The first word of the speech the model jumps to after skipping some is
/// misplaced: the alignment stretches it back over the stretch it left out (a 5 s "Mr."), or puts
/// it inside that stretch with a gap on each side. So every gap between words counts, not only
/// the one before a segment; a word counts from at most [`LONG_WORD`] before its end; a lone
/// word with more than [`PAUSE`] on both sides doesn't end the stretch (its own length isn't
/// counted); and the stretch ends at the last silence the voice detector cut (`cuts`, stream
/// seconds) between the word before it and the start of the word after the one found there
/// (else where that one starts). A stretch that ended at the misplaced word left the rest of
/// the skipped speech at the head of the next piece, under the gap this allows: Accurate lost
/// "to tatters" in 7 of the 26 second-reader copies of the 20-minute file.
///
/// Inside a segment, only the gap after a lone word counts (the gap before a
/// segment's first word always does): on talk with fillers, words stretched over a filler inside
/// a segment re-decoded whole segments for nothing; every skip the 20-minute file needed was
/// before a segment's first word or after a lone word.
///
/// And inside a segment, a word stretched over a silence the voice detector cut
/// (more than [`PAUSE`] after the word before it, before the word's counted start): the next
/// voice's head misplaced as two words, the second stretched over the left-out stretch. A filler
/// in running speech has no cut there (the filler talk's three such words had none; the 20-minute
/// file's eleven real skips all had one).
pub fn skipped_speech(subs: &mut Vec<SubSegment>, time_offset: f64, window_end: f64, single_ending: bool, cuts: &[f64]) -> Option<Skip> {
    // The live measurement runs the rule from earlier versions on this thread too.
    #[cfg(test)]
    if super::tests::OLD_RULE.with(std::cell::Cell::get) {
        return super::tests::old_skipped_speech(subs, time_offset, window_end, single_ending);
    }
    let words: Vec<(usize, f64, f64)> = subs.iter().enumerate().flat_map(|(k, s)| s.words.iter().map(move |w| (k, w.start, w.end))).collect();
    // The end of the last word that ends a wordless stretch, and of the last word.
    let (mut prev, mut last) = (time_offset, time_offset);
    // The end of the words before the segment being read.
    let mut before = time_offset;
    let mut segment = None;
    // A lone word since `prev`: its segment, the end of the words before that, its length.
    let mut lone: Option<(usize, f64, f64)> = None;
    for (i, &(k, start, end)) in words.iter().enumerate() {
        let first = segment != Some(k);
        if first {
            before = last;
            segment = Some(k);
        }
        let counted = start.max(end - LONG_WORD);
        let gap = counted - prev - lone.map_or(0.0, |l| l.2);
        // A word stretched over a silence the voice detector cut, inside a segment
        // (a filler in running speech has no cut there).
        let over_cut = !first && lone.is_none() && counted > start && cuts.iter().any(|c| *c > prev + PAUSE && *c < counted) && !first_rule();
        #[cfg(test)]
        if gap > SKIP_GAP {
            let kind = [(first, "first"), (lone.is_some(), "lone")].iter().find(|k| k.0).map_or("in-segment", |k| k.1);
            super::tests::note_gap(prev, start, end, kind, cuts);
        }
        // Inside a segment only the word after a lone word (the misplaced first
        // word) shows a skip: a plain gap there, or a word stretched over it, is a filler, a
        // laugh or music the model rightly wrote nothing for (decoding it again cost +11 %).
        if (first || lone.is_some() || over_cut) && gap > SKIP_GAP {
            let next = words.get(i + 1).map_or(end, |w| w.1).max(counted);
            // A cut within [`PAUSE`] of the word before the stretch is that
            // word's own pause (the detector pads speech by 0.2 s), not the stretch's end: ending
            // there decoded nothing of it (and a cut in the same frame as `resume` lost the window).
            let until = cuts.iter().copied().rfind(|c| *c > prev + PAUSE && *c <= next).unwrap_or(counted);
            let (from, resume) = lone.map_or((k, before), |l| (l.0, l.1));
            subs.truncate(from);
            return Some(Skip { resume, until: Some(until) });
        }
        let alone = lone.is_none() && start - prev > PAUSE && words.get(i + 1).is_some_and(|w| w.1 - end > PAUSE);
        if alone {
            lone = Some((k, before, (end - start).max(0.0)));
        } else {
            prev = end;
            lone = None;
        }
        last = end;
    }
    (!words.is_empty() && single_ending && last > time_offset && window_end - last > EARLY_STOP).then_some(Skip { resume: last, until: None })
}

/// The live A/B runs the rule (no in-segment word stretched over a cut) on its
/// own thread (`skipped_speech`).
#[cfg(test)]
fn first_rule() -> bool {
    super::tests::FIRST_RULE.with(std::cell::Cell::get)
}

#[cfg(not(test))]
const fn first_rule() -> bool {
    false
}

/// faster-whisper's `word_anomaly_score`: an unlikely word, or one far too short or long.
fn word_anomaly_score(w: &Word) -> f64 {
    let duration = w.end - w.start;
    let mut score = 0.0;
    if w.probability < 0.15 {
        score += 1.0;
    }
    if duration < 0.133 {
        score += (0.133 - duration) * 15.0;
    }
    if duration > 2.0 {
        score += duration - 2.0;
    }
    score
}

/// faster-whisper's `is_segment_anomaly` (its hallucination check): the first eight words that
/// aren't punctuation score 3 or more, or about one per word.
pub fn is_segment_anomaly(words: &[Word]) -> bool {
    if words.is_empty() {
        return false;
    }
    let punctuation = format!("{PREPEND_PUNCTUATION}{APPEND_PUNCTUATION}");
    let words: Vec<&Word> = words.iter().filter(|w| !punctuation.contains(w.word.as_str())).take(8).collect();
    let score: f64 = words.iter().map(|w| word_anomaly_score(w)).sum();
    score >= 3.0 || score + 0.01 >= words.len() as f64
}

/// Words the model itself doubts: their mean probability is below [`RECOVERY_MIN_CONF`].
/// Whisper's "Thank you." over noise starts with a word of probability ~0.01 (mean ~0.5); the
/// speech the recovery is for scores ~0.9.
pub fn doubtful(words: &[Word]) -> bool {
    let p: Vec<f64> = words.iter().map(|w| w.probability).filter(|p| p.is_finite()).collect();
    !p.is_empty() && p.iter().sum::<f64>() / (p.len() as f64) < RECOVERY_MIN_CONF
}

/// The end of the last word of `subs` (else of the last segment).
pub(super) fn last_end(subs: &[SubSegment]) -> Option<f64> {
    subs.iter().rev().flat_map(|s| s.words.iter().rev()).map(|w| w.end).next().or_else(|| subs.last().map(|s| s.end))
}

/// Window `seek .. seek + size` of `feats` (`n_mels × frames`), zero-padded to 30 s.
pub(super) fn window(feats: &Tensor, seek: usize, size: usize) -> candle_core::Result<Tensor> {
    let w = feats.narrow(1, seek, size)?;
    if size >= WINDOW_FRAMES {
        return w.contiguous();
    }
    let pad = Tensor::zeros((feats.dim(0)?, WINDOW_FRAMES - size), DType::F32, feats.device())?;
    Tensor::cat(&[&w, &pad], 1)
}

/// Wait for the queued GPU work, so the stage being timed is charged for it (only
/// when timing: a normal run keeps the queue full).
pub(super) fn settle(timings: Option<&Timings>, device: &candle_core::Device) {
    if timings.is_some() {
        // A failed synchronisation shows up as the next call's error.
        let _ = device.synchronize();
    }
}

/// Recognise 16 kHz mono `audio`. `progress(fraction)` reports how far the windows got.
/// `timings`, when given, collects the time of every stage.
pub fn run(r: &Recogniser, audio: &[f32], s: &Settings, job: &Job, progress: &dyn Fn(f64), timings: Option<&Timings>) -> Result<Output, JobError> {
    let duration = audio.len() as f64 / RATE as f64;
    let (mut stream, map) = {
        let _t = timing::stage(timings, timing::VAD);
        vad::collect_with(audio, s.vad.as_ref(), s.regions.as_deref())
    };
    let mut out = Output { duration, speech: stream.len() as f64 / RATE as f64, language: s.language.clone().unwrap_or_default(), ..Output::default() };
    let forced = match &s.language {
        Some(code) => Some(r.tok.language(code).ok_or_else(|| JobError::bad_request(format!("{} doesn't know the language \"{code}\"", r.variant.name)))?),
        None => None,
    };
    if stream.len() < MIN_SPEECH_SAMPLES {
        return Ok(out);
    }
    stream.extend(std::iter::repeat_n(0.0, HOP));
    let feats = {
        let _t = timing::stage(timings, timing::MEL);
        let feats = r.mel.log_mel(&stream)?;
        settle(timings, feats.device());
        feats
    };
    let content_frames = Mel::frame_count(stream.len()).saturating_sub(1);
    // Where the voice detector cut silences out (stream seconds): a skipped
    // stretch ends at one (`skipped_speech`).
    let cuts: Vec<f64> = map.ends().iter().map(|e| *e as f64 / RATE as f64).collect();
    // A split recognition: its plan, or one card's share of the pieces.
    if s.plan || s.share.is_some() {
        let all = super::rounds::cut(s, &stream, &map, content_frames);
        if s.plan {
            out.language = super::rounds::language(r, &feats, s, content_frames, forced, &mut out, timings)?.1;
            out.pieces = all;
            out.regions = s.regions.clone();
            return Ok(out);
        }
        let (from, to) = s.share.unwrap_or((0, all.len()));
        let to = to.min(all.len());
        if from >= to {
            return Err(JobError::bad_request(format!("pieces {from}..{to} of {}", all.len())));
        }
        let first = super::rounds::context_start(&all, from);
        let context_until = all.get(from).map_or(0, |p| p.0);
        let pieces = all.get(first..to).unwrap_or_default().iter().map(|&(a, b)| super::rounds::Piece::first(a, b)).collect();
        let segments = super::rounds::run(r, &feats, pieces, s, job, progress, timings, forced, &mut out, content_frames, &cuts, context_until)?;
        out.segments = restore(segments, &map);
        return Ok(out);
    }
    // Long speech decodes in batched rounds of pieces cut at silences.
    if let Some(pieces) = super::rounds::pieces_for(s, &stream, &map, content_frames) {
        let segments = super::rounds::run(r, &feats, pieces, s, job, progress, timings, forced, &mut out, content_frames, &cuts, 0)?;
        out.segments = restore(segments, &map);
        return Ok(out);
    }
    // Timestamps even for plain text: they segment long audio and move the windows on.
    let without_timestamps = false;
    let mut seek = 0usize;
    let mut language: Option<(u32, String)> = forced.map(|t| (t, s.language.clone().unwrap_or_default()));
    // The decode's rule masks are built with its options, once per run.
    let mut opts: Option<(Options, Rules, Vec<u32>, usize)> = None;
    let mut rng = Rng::new(0x5eed);
    let mut last_speech = 0.0f64;
    let mut segments: Vec<Segment> = Vec::new();
    // A stretch the model skipped, decoded on its own next (see `skipped_speech`).
    let mut limit: Option<usize> = None;
    // The window goes on after an early stop (see `skipped_speech`).
    let mut resumed = false;
    while seek < content_frames {
        job.check()?;
        let time_offset = seek as f64 / FRAMES_PER_SECOND;
        let limited = limit.take().filter(|l| *l > seek);
        // A window the reference wouldn't decode (the recovery's): what it finds may be noise
        // the VAD kept, which Whisper fills with "Thank you." (turbo's no-speech probability
        // never fires); its segments must look like speech (`is_segment_anomaly`, `doubtful`).
        let recovery = limited.is_some() || std::mem::take(&mut resumed);
        let size = WINDOW_FRAMES.min(content_frames - seek).min(limited.map_or(usize::MAX, |l| l - seek));
        let duration = size as f64 / FRAMES_PER_SECOND;
        let cross = {
            let _t = timing::stage(timings, timing::ENCODER);
            let enc = r.model.encoder.forward(&window(&feats, seek, size)?)?;
            let cross = r.model.decoder.cross_kv(&enc)?;
            settle(timings, feats.device());
            cross
        };
        let (lang_token, lang_code) = match &language {
            Some(l) => l.clone(),
            None => {
                let probs = detect_language(r, &cross)?;
                let (code, p) = probs.first().copied().ok_or_else(|| JobError::internal("no languages in the tokenizer"))?;
                out.language_probability = p;
                let l = (r.tok.language(code).unwrap_or(r.tok.sot), code.to_string());
                language = Some(l.clone());
                l
            }
        };
        out.language = lang_code.clone();
        if s.language_only {
            return Ok(out);
        }
        if opts.is_none() {
            let text = prompt_text(s, &lang_code);
            let (p, i) = decode::prompt_for(&r.tok, lang_token, s.translate, &text, without_timestamps, r.model.dims.text_ctx);
            let o = Options { suppress: r.tok.suppressed(s.verbatim), without_timestamps, fallback: s.fallback };
            let rules = Rules::new(RuleTokens::of(&r.tok), &o, r.model.dims.vocab, r.model.decoder.device())?;
            opts = Some((o, rules, p, i));
        }
        let Some((opts, rules, prompt, sot_index)) = opts.as_ref() else { return Err(JobError::internal("no decode options")) };
        let sot_index = *sot_index;
        let d = {
            let _t = timing::stage(timings, timing::DECODE);
            // Accurate: the beam search stands for the temperature-0 decode.
            let first = match s.beam {
                Some(o) => super::beam::search_batch(&r.model, &cross.as_batch()?, prompt, sot_index, rules, r.tok.no_speech, o, job)?
                    .into_iter()
                    .next()
                    .map(|row| row.decoded(&r.tok)),
                None => None,
            };
            decode::fallback_after(first, &r.model, &cross, &r.tok, prompt, sot_index, opts, rules, &mut rng, job)?
        };
        if d.no_speech_prob > decode::NO_SPEECH_THRESHOLD && d.avg_logprob <= decode::LOGPROB_THRESHOLD {
            seek += size;
            progress(seek.min(content_frames) as f64 / content_frames as f64);
            continue;
        }
        let previous_seek = seek;
        let (mut subs, next, single_ending) = split_by_timestamps(r.tok.timestamp_begin, &d.tokens, time_offset, size, duration, seek);
        seek = next;
        if s.word_timestamps {
            let text: Vec<u32> = subs.iter().flat_map(|x| x.tokens.iter().copied().filter(|t| *t < r.tok.eot)).collect();
            let sot = r.tok.sot_sequence_for(lang_token, s.translate);
            let alignment = {
                let _t = timing::stage(timings, timing::DTW);
                find_alignment(&r.model, &cross, &r.tok, &sot, &text, size, r.variant.alignment_heads, word_language(s, &lang_code), job)?
            };
            last_speech = add_word_timestamps(&mut subs, alignment, r.tok.eot, time_offset, last_speech);
            super::align::join_unspaced_words(&mut subs, word_language(s, &lang_code));
            if recovery {
                subs.retain(|x| !is_segment_anomaly(&x.words) && !doubtful(&x.words));
            }
            if !single_ending
                && let Some(end) = last_end(&subs)
                && end > time_offset
            {
                seek = (end * FRAMES_PER_SECOND).round() as usize;
            }
            if let Some(end) = last_end(&subs) {
                last_speech = end;
            }
        }
        // After the VAD the stream is speech, but the model sometimes skips some of it: it
        // stops early (a window ending on a single timestamp, which the reference trusts and
        // jumps past), or it writes the next speech over a stretch it didn't transcribe (a word
        // fragment in front of a new voice made it drop a whole reader on the fixtures). Both
        // show as speech without words; the next window starts at the last word before it.
        if s.vad.is_some()
            && s.word_timestamps
            && limited.is_none()
            && let Some(skip) = skipped_speech(&mut subs, time_offset, time_offset + duration, single_ending, &cuts)
        {
            seek = (skip.resume * FRAMES_PER_SECOND).round() as usize;
            limit = skip.until.map(|u| (u * FRAMES_PER_SECOND).round() as usize).filter(|u| *u > seek);
            resumed = skip.until.is_none();
            last_speech = last_end(&subs).unwrap_or(skip.resume);
        }
        // Never go backwards (a window that made no progress moves on by its own length).
        if seek <= previous_seek && limit.is_none() {
            seek = previous_seek + size;
        }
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
        progress(seek.min(content_frames) as f64 / content_frames as f64);
    }
    out.segments = restore(segments, &map);
    Ok(out)
}

/// Map stream times back to the audio (faster-whisper's `restore_speech_timestamps`).
pub fn restore(segments: Vec<Segment>, map: &ChunkMap) -> Vec<Segment> {
    segments
        .into_iter()
        .map(|mut seg| {
            if seg.words.is_empty() {
                seg.start = map.original(seg.start, None, false);
                seg.end = map.original(seg.end, None, true);
            } else {
                for w in &mut seg.words {
                    let c = map.chunk_index((w.start + w.end) / 2.0, false);
                    w.start = map.original(w.start, Some(c), false);
                    w.end = map.original(w.end, Some(c), false);
                }
                if let (Some(a), Some(b)) = (seg.words.first(), seg.words.last()) {
                    seg.start = a.start;
                    seg.end = b.end;
                }
            }
            seg
        })
        .collect()
}

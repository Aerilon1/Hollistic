//! Auto Captions across both cards ([`crate::split`]).
//!
//! Whisper decodes long speech in pieces cut at silences, each from the same seed whatever the
//! batch (`ml::speech::whisper::rounds`), so a recognition splits by pieces:
//!
//! 1. **The plan** on its own card: the job's voice detection, the cut and the language,
//!    nothing decoded ([`RecogniseSplit::plan`]).
//! 2. **A share per card**: the plan's voice regions (no second detector: two cards could cut
//!    differently), its language, pieces `[from, to)`. The worker decodes the pieces before a
//!    share's first back to 2.8 s of speech for their last word only (the first-word rule of the
//!    word timing reads it), then its own.
//! 3. **The merge** ([`merge`]): the shares are disjoint in time, so their segments in share order
//!    are the unsplit order; words renumbered to their segments.
//!
//! Every request of a split runs Whisper in f16 (the 2080 Ti's precision; the 5060 Ti loads an f16
//! copy beside its bf16 one), so the transcript's engine name and tag are one precision. A split is
//! taken only when an earlier version would have sent the whole job to the second card, whose precision the
//! transcript name was guessed with. The aligner's segment list splits the same way ([`align`]).

use std::ops::Range;
use std::path::Path;

use effectcraft_ml_protocol::{AlignParams, AlignReply, Command, RecogniseParams, RecogniseReply, RecogniseSplit};

use effectcraft_ml_protocol::precision::Precision;

use super::{ALIGNER_ID, RECOGNISE_LABEL, Stage, with_models};
use crate::route::Target;
use crate::split::{Lease, Share, SplitKind, kind_on, plan, prior, run_shares, run_shares_of};
use crate::worker::MlHost;

/// Speech shorter than this runs on one card (Whisper's pieces are up to 30 s).
pub const MIN_SPLIT_SECS: f64 = 60.0;
/// Whisper's mel frames per second.
const FRAMES: f64 = 100.0;

/// Seconds of the WAV file `path` from its header (PCM or float, any rate); `None` when it isn't
/// one.
pub fn wav_seconds(path: &Path) -> Option<f64> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut head = [0u8; 4096];
    let n = f.read(&mut head).ok()?;
    let b = head.get(..n)?;
    if b.get(0..4) != Some(b"RIFF") || b.get(8..12) != Some(b"WAVE") {
        return None;
    }
    let len = std::fs::metadata(path).ok()?.len();
    let (mut at, mut rate, mut block) = (12usize, 0u32, 0u16);
    while let Some(id) = b.get(at..at + 4) {
        let size = u32::from_le_bytes(b.get(at + 4..at + 8)?.try_into().ok()?) as usize;
        let body = at + 8;
        if id == b"fmt " {
            rate = u32::from_le_bytes(b.get(body + 4..body + 8)?.try_into().ok()?);
            block = u16::from_le_bytes(b.get(body + 12..body + 14)?.try_into().ok()?);
        } else if id == b"data" {
            let bytes = (size as u64).min(len.saturating_sub(body as u64));
            return (rate > 0 && block > 0).then(|| bytes as f64 / f64::from(block) / f64::from(rate));
        }
        at = body.checked_add(size + (size & 1))?;
    }
    None
}

/// Both cards for the recognition of `wav`, when it is long enough and splitting it is planned to
/// win (an estimate from its length; the plan request has the real pieces).
pub fn lease_for(host: &MlHost, wav: &Path) -> Option<Lease> {
    let router = host.router()?;
    let secs = wav_seconds(wav)?;
    if secs < MIN_SPLIT_SECS {
        return None;
    }
    let lease = router.split(SplitKind::Captions, RECOGNISE_LABEL)?;
    if lease.single != Target::Second {
        // The transcript's name was guessed with the primary's precision: one card, as before.
        return None;
    }
    let pieces = (secs / 30.0).ceil().max(1.0) as usize;
    let weights = vec![30.0 * FRAMES; pieces];
    let (p, s) = lease.lanes(prior(SplitKind::Captions).load);
    let cuts: Vec<usize> = (1..pieces).collect();
    (plan(&weights, &cuts, p, s, lease.single).len() > 1).then_some(lease)
}

/// A split's result (`None`: none was tried), else `one` (the single
/// request): a split that failed for anything but a cancel (out of memory or a crash on the plan's
/// card, a primary share's failure) runs as one request, as Sidon's does, so the job never fails
/// where an unsplit run would have finished.
pub(super) fn or_one_request<T>(tried: Option<Result<T, String>>, what: &str, one: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    match tried {
        Some(Err(e)) if e != "cancelled" => {
            log::warn!("Auto Captions: the {what} split across both cards failed ({e}); it runs as one request");
            one()
        }
        Some(r) => r,
        None => one(),
    }
}

fn split_of(plan: bool, regions: Vec<[u64; 2]>, share: Option<[u32; 2]>) -> RecogniseSplit {
    RecogniseSplit { plan, regions, share, precision: Some(Precision::F16.name().to_string()) }
}

/// The recognition `params` split over `lease` ([`lease_for`]). `ids` / `hint` as
/// [`with_models`]'s; `progress` as the stage's.
pub(super) fn recognise(
    host: &MlHost,
    lease: &Lease,
    params: &RecogniseParams,
    ids: &[String],
    hint: &str,
    progress: &dyn Fn(f64, &str) -> bool,
) -> Result<RecogniseReply, String> {
    let on = |t: Target, f: &dyn Fn() -> Result<RecogniseReply, String>| effectcraft_render::ai::on_lane(Lease::lane_of(t), f);
    let planned: RecogniseReply = on(lease.single, &|| {
        let quiet = |_: f64, m: &str| progress(0.0, m);
        let cmd = Command::Recognise(RecogniseParams { split: Some(split_of(true, vec![], None)), ..params.clone() });
        with_models(host, &cmd, ids, &Stage::new(&quiet, 0.0, 0.0), hint, RECOGNISE_LABEL)
    })?;
    let pieces = planned.pieces.clone().unwrap_or_default();
    let weights: Vec<f64> = pieces.iter().map(|[a, b]| f64::from(b.saturating_sub(*a))).collect();
    let cuts: Vec<usize> = (1..pieces.len()).collect();
    let (p, s) = lease.lanes(0.0);
    let shares: Vec<Share> = plan(&weights, &cuts, p, s, lease.single);
    let regions = planned.regions.clone().unwrap_or_default();
    let language = Some(planned.language.clone()).filter(|l| !l.is_empty());
    let n = pieces.len();
    let work = |_: Target, range: Range<usize>, share_progress: &dyn Fn(f64) -> bool| -> Result<RecogniseReply, String> {
        let pr = |f: f64, _: &str| share_progress(f);
        let whole = range.start == 0 && range.end >= n;
        let split = if whole { split_of(false, regions.clone(), None) } else { split_of(false, regions.clone(), Some([range.start as u32, range.end as u32])) };
        let cmd = Command::Recognise(RecogniseParams { language: language.clone().or_else(|| params.language.clone()), split: Some(split), ..params.clone() });
        with_models(host, &cmd, ids, &Stage::new(&pr, 0.0, 1.0), hint, RECOGNISE_LABEL)
    };
    let parts = run_shares(lease, &weights, &shares, &|f| progress(f, "Recognising"), &work)?;
    Ok(merge(&planned, parts))
}

/// The shares' replies (in share order) as one: their segments and words in order, each word's
/// segment index moved past the shares before it, the plan's language, its probability, duration
/// and speech, the timings summed.
pub fn merge(planned: &RecogniseReply, parts: Vec<RecogniseReply>) -> RecogniseReply {
    let mut out = RecogniseReply {
        language: planned.language.clone(),
        language_probability: planned.language_probability,
        duration: planned.duration,
        speech: planned.speech,
        ..RecogniseReply::default()
    };
    for part in parts {
        if out.engine.is_empty() {
            (out.engine, out.model) = (part.engine.clone(), part.model.clone());
        }
        let base = u32::try_from(out.segments.len()).unwrap_or(u32::MAX);
        out.words.extend(part.words.into_iter().map(|mut w| {
            w.seg = w.seg.saturating_add(base);
            w
        }));
        out.segments.extend(part.segments);
        if let Some(t) = part.timings {
            let sum = out.timings.get_or_insert_with(Default::default);
            for (k, v) in t {
                *sum.entry(k).or_insert(0.0) += v;
            }
        }
    }
    out
}

/// The aligner's request `cmd` over its segments split across `lease`'s cards when that wins (its
/// words in segment order, as one request answers them); `None`: run it as one request.
pub(super) fn align(host: &MlHost, lease: &Lease, cmd: &AlignParams, hint: &str, progress: &dyn Fn(f64, &str) -> bool) -> Option<Result<AlignReply, String>> {
    if !kind_on(SplitKind::Align, crate::split::forced_now()) || cmd.segments.len() < 2 {
        return None;
    }
    let weights: Vec<f64> = cmd.segments.iter().map(|s| (s.end.unwrap_or(0.0) - s.start.unwrap_or(0.0)).max(0.0)).collect();
    let cuts: Vec<usize> = (1..weights.len()).collect();
    // Its own speeds (seconds of speech), not the recognition's (mel frames).
    let (p, s) = lease.lanes_of(SplitKind::Align, prior(SplitKind::Align).load);
    let shares = plan(&weights, &cuts, p, s, lease.single);
    if shares.len() < 2 {
        return None;
    }
    let ids = [ALIGNER_ID.to_string()];
    let work = |_: Target, range: Range<usize>, share_progress: &dyn Fn(f64) -> bool| -> Result<AlignReply, String> {
        let pr = |f: f64, _: &str| share_progress(f);
        let part = AlignParams { segments: cmd.segments.get(range).map(<[_]>::to_vec).unwrap_or_default(), ..cmd.clone() };
        with_models(host, &Command::Align(part), &ids, &Stage::new(&pr, 0.0, 1.0), hint, RECOGNISE_LABEL)
    };
    Some(run_shares_of(SplitKind::Align, lease, &weights, &shares, &|f| progress(f, "Aligning"), &work).map(|parts| {
        let mut out = AlignReply::default();
        for p in parts {
            if out.model.is_empty() {
                out.model = p.model.clone();
            }
            out.words.extend(p.words);
            if let Some(t) = p.timings {
                let sum = out.timings.get_or_insert_with(Default::default);
                for (k, v) in t {
                    *sum.entry(k).or_insert(0.0) += v;
                }
            }
        }
        out
    }))
}

#[cfg(test)]
mod tests {
    use effectcraft_ml_protocol::{RSegment, RWord};

    use super::*;

    fn word(text: &str, start: f64, seg: u32) -> RWord {
        RWord { text: text.into(), start, end: start + 0.2, conf: 0.9, seg }
    }

    fn seg(start: f64) -> RSegment {
        RSegment { start, end: start + 1.0, ..RSegment::default() }
    }

    /// The shares' segments follow each other; each word points at its segment in the whole.
    #[test]
    fn shares_merge_in_order_with_their_words_renumbered() {
        let planned = RecogniseReply { language: "en".into(), language_probability: 0.93, duration: 90.0, speech: 70.0, ..RecogniseReply::default() };
        let a = RecogniseReply {
            engine: "whisper large-v3-turbo fast f16".into(),
            language: "en".into(),
            language_probability: 1.0,
            words: vec![word("one", 0.0, 0), word("two", 1.5, 1)],
            segments: vec![seg(0.0), seg(1.5)],
            timings: Some([("decode".to_string(), 1.0)].into()),
            ..RecogniseReply::default()
        };
        let b = RecogniseReply {
            engine: "whisper large-v3-turbo fast f16".into(),
            words: vec![word("three", 40.0, 0), word("four", 41.0, 0), word("five", 45.0, 1)],
            segments: vec![seg(40.0), seg(45.0)],
            timings: Some([("decode".to_string(), 2.0)].into()),
            ..RecogniseReply::default()
        };
        let m = merge(&planned, vec![a, b]);
        assert_eq!((m.language.as_str(), m.language_probability, m.duration, m.speech), ("en", 0.93, 90.0, 70.0), "the plan's");
        assert_eq!(m.engine, "whisper large-v3-turbo fast f16");
        assert_eq!(m.words.iter().map(|w| (w.text.as_str(), w.seg)).collect::<Vec<_>>(), [("one", 0), ("two", 1), ("three", 2), ("four", 2), ("five", 3)]);
        assert_eq!(m.segments.iter().map(|s| s.start).collect::<Vec<_>>(), [0.0, 1.5, 40.0, 45.0]);
        assert_eq!(m.timings.unwrap().get("decode"), Some(&3.0));
    }

    /// A WAV header gives the length: 16-bit stereo at 48 kHz, float mono at 16 kHz; junk is `None`.
    #[test]
    fn wav_seconds_reads_the_header() {
        let dir = std::env::temp_dir().join(format!("ec-wavsecs-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let write = |name: &str, rate: u32, channels: u16, bits: u16, frames: usize| {
            let block = channels * bits / 8;
            let data = frames * usize::from(block);
            let mut b = Vec::new();
            b.extend(b"RIFF");
            b.extend(&(36 + data as u32).to_le_bytes());
            b.extend(b"WAVEfmt ");
            b.extend(&16u32.to_le_bytes());
            b.extend(&(if bits == 32 { 3u16 } else { 1u16 }).to_le_bytes());
            b.extend(&channels.to_le_bytes());
            b.extend(&rate.to_le_bytes());
            b.extend(&(rate * u32::from(block)).to_le_bytes());
            b.extend(&block.to_le_bytes());
            b.extend(&bits.to_le_bytes());
            b.extend(b"data");
            b.extend(&(data as u32).to_le_bytes());
            b.extend(vec![0u8; data]);
            let p = dir.join(name);
            std::fs::write(&p, b).unwrap();
            p
        };
        assert_eq!(wav_seconds(&write("a.wav", 48_000, 2, 16, 96_000)), Some(2.0));
        assert_eq!(wav_seconds(&write("b.wav", 16_000, 1, 32, 8_000)), Some(0.5));
        std::fs::write(dir.join("c.wav"), b"not a wav").unwrap();
        assert_eq!(wav_seconds(&dir.join("c.wav")), None);
        assert_eq!(wav_seconds(&dir.join("missing.wav")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! Recogniser output → transcript words: the hallucination filter, repetition loops, word
//! length caps, filler tags, and the 16 kHz mono audio the recogniser reads.

use effectcraft_project::captions::Word;
use effectcraft_time::Tick;

use crate::silence::Envelope;
use crate::speech::Recognised;

/// The recogniser's rate.
pub const RATE: u32 = 16_000;

/// Words longer than this are trimmed (pauses folded into a word's duration).
const MAX_WORD: f64 = 1.2;

const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "er", "erm", "hmm", "hm", "mm", "mhm", "ah", "eh", "uhm"];

fn bare(w: &str) -> String {
    w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()
}

/// Whether a token is a filler word.
pub fn is_filler(w: &str) -> bool {
    FILLERS.contains(&bare(w).as_str())
}

/// Interleaved stereo → mono (the channels averaged).
/// Split out of [`to_16k`] for the host's block reader.
pub fn downmix(stereo: &[f32]) -> Vec<f32> {
    stereo.chunks(2).map(|c| (c.first().copied().unwrap_or(0.0) + c.get(1).copied().unwrap_or(0.0)) * 0.5).collect()
}

/// Interleaved stereo at `rate` → 16 kHz mono. through the shared Kaiser
/// resampler (`effectcraft-resample`; it was a 63-tap Blackman sinc).
pub fn to_16k(stereo: &[f32], rate: u32) -> Vec<f32> {
    resample(&downmix(stereo), rate, RATE)
}

/// Mono `rate` → `to` Hz, band-limited (`effectcraft_resample::resample`).
pub fn resample(x: &[f32], rate: u32, to: u32) -> Vec<f32> {
    effectcraft_resample::resample(x, rate, to)
}

/// Prepare recogniser audio in place: DC removed (a one-pole high-pass at 40 Hz), the level set
/// from the speech itself (the 90th percentile of 10 ms window levels → −12 dBFS, so a decoder
/// glitch or a click can't set the gain and leave the speech too quiet to hear), clamped to ±1.
/// Non-finite samples become silence.
pub fn normalise(x: &mut [f32]) {
    let r = 1.0 - 2.0 * std::f32::consts::PI * 40.0 / RATE as f32;
    let (mut px, mut py) = (0.0f32, 0.0f32);
    for v in x.iter_mut() {
        let s = if v.is_finite() { *v } else { 0.0 };
        let y = s - px + r * py;
        px = s;
        py = y;
        *v = y;
    }
    let mut levels: Vec<f32> = x.chunks(160).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len().max(1) as f32).sqrt()).collect();
    if levels.is_empty() {
        return;
    }
    let k = ((levels.len() as f64 * 0.9) as usize).min(levels.len() - 1);
    let (_, loud, _) = levels.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    let loud = *loud;
    if loud > 1e-6 {
        // Never more than +40 dB: near-silence stays quiet.
        let g = (0.25 / loud).min(100.0);
        for v in x.iter_mut() {
            *v = (*v * g).clamp(-1.0, 1.0);
        }
    }
}

/// Where to cut audio of `secs` seconds into pieces of at most `max` seconds: at the quietest
/// point of the last 30 s before each limit. Returns piece boundaries (seconds), first 0, last
/// `secs`.
pub fn pieces(env: &Envelope, secs: f64, max: f64) -> Vec<f64> {
    let mut cuts = vec![0.0];
    let mut t = 0.0;
    while secs - t > max {
        let lo = t + (max - 30.0).max(max * 0.5);
        let hi = t + max;
        let (i0, i1) = (Envelope::index(lo), Envelope::index(hi));
        let best = (i0..i1).min_by(|a, b| {
            let va = env.db.get(*a).copied().filter(|v| !v.is_nan()).unwrap_or(0.0);
            let vb = env.db.get(*b).copied().filter(|v| !v.is_nan()).unwrap_or(0.0);
            va.total_cmp(&vb)
        });
        let c = best.map(|i| i as f64 * crate::silence::HOP).unwrap_or(hi).clamp(t + 1.0, hi);
        cuts.push(c);
        t = c;
    }
    cuts.push(secs);
    cuts
}

/// Where to listen for the language: up to `n` windows of `len` seconds
/// spread over audio of `secs` seconds (`env` its envelope from 0). Each of `n` equal parts
/// gives the window starting at its first speech (within 30 dB of the audio's loud parts); a
/// part without speech, or whose speech the previous window already holds, gives none.
pub fn speech_windows(env: &Envelope, secs: f64, n: usize, len: f64) -> Vec<(f64, f64)> {
    let mut levels: Vec<f32> = env.db.iter().copied().filter(|v| v.is_finite()).collect();
    if levels.is_empty() || n == 0 || secs <= 0.0 {
        return vec![];
    }
    let k = ((levels.len() as f64 * 0.9) as usize).min(levels.len() - 1);
    let (_, loud, _) = levels.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    let floor = (*loud - 30.0).max(-60.0);
    let mut out: Vec<(f64, f64)> = vec![];
    for i in 0..n {
        let (a, b) = (secs * i as f64 / n as f64, secs * (i + 1) as f64 / n as f64);
        let from = out.last().map_or(a, |w| w.1.max(a));
        let (i0, i1) = (Envelope::index(from), Envelope::index(b));
        let Some(first) = (i0..i1).find(|j| env.db.get(*j).is_some_and(|v| v.is_finite() && *v > floor)) else { continue };
        let start = first as f64 * crate::silence::HOP;
        out.push((start, (start + len).min(secs)));
    }
    out
}

/// The mean level (dBFS, one decimal) of the envelope's windows in `[a, b]` media
/// seconds (windows that weren't analysed don't count); `None` when none was.
pub fn word_level(env: &Envelope, a: f64, b: f64) -> Option<f32> {
    let (i0, i1) = (Envelope::index(a), Envelope::index(b).max(Envelope::index(a) + 1));
    let v: Vec<f32> = (i0..i1).filter_map(|i| env.db.get(i).copied()).filter(|d| d.is_finite()).collect();
    (!v.is_empty()).then(|| (v.iter().sum::<f32>() / v.len() as f32 * 10.0).round() / 10.0)
}

/// Recogniser output for a piece starting at media time `offset` (seconds) → clean words.
/// `env` (the piece's own audio, media time) drops words that lie entirely in silence.
pub fn clean(r: &Recognised, offset: f64, env: Option<&Envelope>, floor_db: f32) -> Vec<Word> {
    // Segments that are probably hallucinated: high no-speech probability and low confidence,
    // or a compression ratio typical of repetition loops.
    let bad: Vec<(f64, f64)> =
        r.segments.iter().filter(|s| (s.no_speech > 0.6 && s.avg_logprob < -1.0) || s.compression > 2.6).map(|s| (s.start, s.end)).collect();
    let in_bad = |a: f64, b: f64| bad.iter().any(|(s, e)| a >= *s - 1e-3 && b <= *e + 1e-3);
    let silent = |a: f64, b: f64| -> bool {
        let Some(env) = env else { return false };
        let (i0, i1) = (Envelope::index(a + offset), Envelope::index(b + offset).max(Envelope::index(a + offset) + 1));
        let loud = (i0..i1).any(|i| env.db.get(i).is_some_and(|v| v.is_nan() || *v > floor_db));
        !loud
    };
    let mut words: Vec<Word> = vec![];
    for w in &r.words {
        let text = w.text.trim();
        if text.is_empty() || w.end.is_nan() || w.end < w.start || !w.start.is_finite() {
            continue;
        }
        if in_bad(w.start, w.end) || silent(w.start, w.end) {
            continue;
        }
        let end = w.end.min(w.start + MAX_WORD);
        let mut word = Word::new(text, Tick::from_seconds_f64(w.start + offset), Tick::from_seconds_f64(end + offset));
        word.conf = w.conf.clamp(0.0, 1.0);
        word.filler = is_filler(text);
        // How loud it was said (for Emphasis): the mean level of its windows.
        word.level = env.and_then(|e| word_level(e, w.start + offset, end + offset));
        words.push(word);
    }
    // Repetition loops: an n-gram (n ≤ 4) repeated three times or more in a row keeps one copy.
    fn gram(words: &[Word], k: usize, n: usize) -> Vec<String> {
        words.get(k..k + n).map(|ws| ws.iter().map(|w| bare(&w.text)).collect()).unwrap_or_default()
    }
    for n in (1..=4).rev() {
        let mut i = 0;
        while i + 3 * n <= words.len() {
            let g = gram(&words, i, n);
            let mut reps = 1;
            while i + (reps + 1) * n <= words.len() && gram(&words, i + reps * n, n) == g {
                reps += 1;
            }
            if reps >= 3 {
                words.drain(i + n..i + reps * n);
            }
            i += 1;
        }
    }
    // Words don't overlap: each ends where the next starts at the latest.
    words.sort_by_key(|w| w.start);
    for k in 1..words.len() {
        let next = words[k].start;
        if words[k - 1].end > next {
            words[k - 1].end = next.max(words[k - 1].start + Tick(1));
        }
    }
    stretch_short(&mut words);
    words
}

/// The words of a file's pieces joined (each piece [`clean`]ed on its
/// own): time-ordered, a word ends where the next starts at the latest (a piece's last word,
/// lengthened into what was silence in its piece, may reach into the next piece's first), then
/// too-short words lengthened again across the joins ([`stretch_short`], never past a
/// neighbour's start).
pub fn join_pieces(words: &mut [Word]) {
    words.sort_by_key(|w| w.start);
    for k in 1..words.len() {
        let next = words.get(k).map(|w| w.start);
        if let (Some(next), Some(prev)) = (next, words.get_mut(k - 1))
            && prev.end > next
        {
            prev.end = next.max(prev.start + Tick(1));
        }
    }
    stretch_short(words);
}

/// The shortest a word lasts (seconds). Aligned short words ("a", "I",
/// "to") can come out at 20 ms; they are spoken words, so they're lengthened, never dropped.
pub const MIN_WORD: f64 = 0.040;

/// Lengthen every word shorter than [`MIN_WORD`] (time-ordered, non-overlapping `words`): into
/// the gap after it, then the gap before it, then time from its neighbours (each keeping
/// [`MIN_WORD`]); two short neighbours share their time equally. Words never overlap after.
pub fn stretch_short(words: &mut [Word]) {
    let min = Tick::from_seconds_f64(MIN_WORD);
    for k in 0..words.len() {
        let Some(w) = words.get(k) else { continue };
        if w.end - w.start >= min {
            continue;
        }
        let mut need = min - (w.end - w.start);
        let after = words.get(k + 1).map(|n| n.start);
        let before = k.checked_sub(1).and_then(|i| words.get(i)).map(|p| p.end).unwrap_or(Tick::ZERO);
        let Some(w) = words.get_mut(k) else { continue };
        // The gaps after and before it.
        let take = after.map_or(need, |n| need.min((n - w.end).max(Tick::ZERO)));
        w.end += take;
        need -= take;
        let take = need.min((w.start - before).max(Tick::ZERO));
        w.start -= take;
        need -= take;
        // Its neighbours' time, each keeping the minimum.
        if need > Tick::ZERO
            && let Some(n) = words.get_mut(k + 1)
        {
            let take = need.min((n.end - n.start - min).max(Tick::ZERO));
            n.start += take;
            need -= take;
            if let Some(w) = words.get_mut(k) {
                w.end += take;
            }
        }
        if need > Tick::ZERO
            && let Some(i) = k.checked_sub(1)
            && let Some(p) = words.get_mut(i)
        {
            let take = need.min((p.end - p.start - min).max(Tick::ZERO));
            p.end -= take;
            need -= take;
            if let Some(w) = words.get_mut(k) {
                w.start -= take;
            }
        }
        // Still short: it and the shorter neighbour split their time.
        if need > Tick::ZERO
            && let (Some(w), Some(n)) = (words.get(k), words.get(k + 1))
        {
            let mid = Tick(w.start.0 + (n.end.0 - w.start.0) / 2);
            if mid > w.end && mid >= n.start {
                if let Some(w) = words.get_mut(k) {
                    w.end = mid;
                }
                if let Some(n) = words.get_mut(k + 1) {
                    n.start = mid;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::speech::{RSegment, RWord};

    fn w(text: &str, s: f64, e: f64) -> RWord {
        RWord { text: text.into(), start: s, end: e, conf: 0.9 }
    }

    #[test]
    fn hallucinated_segments_and_loops_are_dropped() {
        let r = Recognised {
            words: vec![
                w("Hello", 0.0, 0.4),
                w("world.", 0.5, 0.9),
                w("Thank", 5.0, 5.2),
                w("you", 5.2, 5.4),
                w("so", 6.0, 6.1),
                w("so", 6.1, 6.2),
                w("so", 6.2, 6.3),
                w("so", 6.3, 6.4),
                w("um", 7.0, 7.3),
                w("long", 8.0, 10.0),
            ],
            segments: vec![
                RSegment { start: 0.0, end: 1.0, no_speech: 0.1, avg_logprob: -0.2, compression: 1.2 },
                RSegment { start: 5.0, end: 5.5, no_speech: 0.9, avg_logprob: -1.4, compression: 1.0 },
            ],
            ..Default::default()
        };
        let out = clean(&r, 10.0, None, -50.0);
        let texts: Vec<&str> = out.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["Hello", "world.", "so", "um", "long"]);
        assert_eq!(out[0].start, Tick::from_seconds_f64(10.0));
        assert!(out[3].filler);
        // Capped at 1.2 s.
        assert_eq!(out[4].end - out[4].start, Tick::from_seconds_f64(1.2));
    }

    /// Two pieces cleaned on their own: the first's short last word was
    /// lengthened into what was silence in its piece and reaches into the second piece's first
    /// word. Joined, no two words overlap and each keeps 40 ms.
    #[test]
    fn edge_words_of_two_pieces_never_overlap() {
        let piece = |words: Vec<RWord>, offset: f64| clean(&Recognised { words, ..Default::default() }, offset, None, -50.0);
        let mut words = piece(vec![w("so", 0.0, 0.5), w("a", 0.98, 1.0)], 0.0);
        let second = piece(vec![w("cat", 0.01, 0.4), w("sat", 0.5, 0.9)], 1.0);
        assert!(words.last().unwrap().end > second[0].start, "the case: the pieces overlap before they're joined");
        words.extend(second);
        join_pieces(&mut words);
        assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), vec!["so", "a", "cat", "sat"]);
        let min = Tick::from_seconds_f64(MIN_WORD);
        for p in words.windows(2) {
            assert!(p[0].end <= p[1].start, "{words:?}");
        }
        assert!(words.iter().all(|x| x.end - x.start >= min), "{words:?}");
    }

    /// A 20 ms word is a spoken word: it keeps its text and gets 40 ms, from
    /// the gap after it, else its neighbours; a short word in a hallucinated segment still goes.
    #[test]
    fn short_words_are_lengthened_not_dropped() {
        let ms = |v: i64| Tick::from_seconds_f64(v as f64 / 1000.0);
        let r = Recognised {
            words: vec![w("I", 0.0, 0.3), w("a", 0.3, 0.32), w("cat.", 0.4, 0.8), w("x", 5.0, 5.01)],
            segments: vec![
                RSegment { start: 0.0, end: 1.0, no_speech: 0.1, avg_logprob: -0.2, compression: 1.2 },
                RSegment { start: 5.0, end: 5.5, no_speech: 0.9, avg_logprob: -1.4, compression: 1.0 },
            ],
            ..Default::default()
        };
        let out = clean(&r, 0.0, None, -50.0);
        let texts: Vec<&str> = out.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, vec!["I", "a", "cat."]);
        assert_eq!((out[1].start, out[1].end), (ms(300), ms(340)), "into the gap after it");
        // No gap: borrowed from the neighbours, which keep at least 40 ms; never overlapping.
        let mut tight =
            vec![Word::new("to", ms(0), ms(100)), Word::new("a", ms(100), ms(110)), Word::new("b", ms(110), ms(120)), Word::new("go", ms(120), ms(300))];
        stretch_short(&mut tight);
        for x in &tight {
            assert!(x.end - x.start >= ms(40), "{tight:?}");
        }
        for p in tight.windows(2) {
            assert!(p[0].end <= p[1].start, "{tight:?}");
        }
        assert_eq!(tight.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), vec!["to", "a", "b", "go"]);
        // Two words squeezed into 30 ms share it.
        let mut pair = vec![Word::new("a", ms(0), ms(10)), Word::new("b", ms(10), ms(30))];
        stretch_short(&mut pair);
        assert_eq!((pair[0].end, pair[1].start), (ms(15), ms(15)), "{pair:?}");
    }

    #[test]
    fn words_in_silence_are_dropped() {
        let mut env = Envelope { db: vec![-80.0; 300], ..Default::default() };
        for v in env.db.iter_mut().take(100) {
            *v = -20.0;
        }
        let r = Recognised { words: vec![w("real", 0.2, 0.5), w("ghost", 2.0, 2.4)], ..Default::default() };
        let out = clean(&r, 0.0, Some(&env), -50.0);
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn resampling_keeps_the_length_and_a_low_tone() {
        let rate = 48_000;
        let x: Vec<f32> = (0..rate).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / rate as f32).sin()).collect();
        let y = resample(&x, rate, RATE);
        assert_eq!(y.len(), 16_000);
        let rms = (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt();
        assert!((rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.05, "{rms}");
        // A tone above the new Nyquist is filtered out.
        let hi: Vec<f32> = (0..rate).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 12_000.0 / rate as f32).sin()).collect();
        let y = resample(&hi, rate, RATE);
        let rms = (y.iter().skip(100).map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt();
        assert!(rms < 0.05, "{rms}");
    }

    #[test]
    fn a_glitch_does_not_set_the_gain() {
        let mut x: Vec<f32> = (0..16_000 * 4).map(|i| 0.1 * (i as f32 * 0.2).sin()).collect();
        // A decoder glitch: a short burst far beyond full scale.
        for v in x.iter_mut().skip(30_000).take(20) {
            *v = 17.0;
        }
        x[100] = f32::NAN;
        normalise(&mut x);
        let rms = (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt();
        assert!((rms - 0.25).abs() < 0.03, "{rms}");
        assert!(x.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }

    /// Three windows of speech spread over the audio, none in silence.
    #[test]
    fn language_windows_listen_to_speech_across_the_piece() {
        // 300 s: silence for the first 20 s and from 150 s to 200 s, speech elsewhere.
        let mut env = Envelope { db: vec![-20.0; 100 * 300], ..Default::default() };
        for i in (0..100 * 20).chain(100 * 150..100 * 200) {
            env.db[i] = -90.0;
        }
        let w = speech_windows(&env, 300.0, 3, 30.0);
        assert_eq!(w.len(), 3, "{w:?}");
        assert!((w[0].0 - 20.0).abs() < 0.02 && (w[0].1 - 50.0).abs() < 0.02, "{w:?}");
        assert!((w[1].0 - 100.0).abs() < 0.02, "{w:?}");
        assert!((w[2].0 - 200.0).abs() < 0.02, "the silent start of the last part is skipped: {w:?}");
        // Short audio: one window; silence: none.
        let short = Envelope { db: vec![-20.0; 100 * 12], ..Default::default() };
        assert_eq!(speech_windows(&short, 12.0, 3, 30.0), vec![(0.0, 12.0)]);
        let quiet = Envelope { db: vec![-96.0; 100 * 12], ..Default::default() };
        assert!(speech_windows(&quiet, 12.0, 3, 30.0).is_empty());
    }

    #[test]
    fn long_audio_is_cut_at_quiet_points() {
        let mut env = Envelope { db: vec![-20.0; 100 * 1300], ..Default::default() };
        env.db[100 * 590] = -90.0;
        let cuts = pieces(&env, 1300.0, 600.0);
        assert_eq!(cuts.first(), Some(&0.0));
        assert!((cuts[1] - 590.0).abs() < 0.02, "{cuts:?}");
        assert_eq!(cuts.last(), Some(&1300.0));
        assert!(cuts.windows(2).all(|w| w[1] - w[0] <= 600.0 + 1e-9));
    }
}

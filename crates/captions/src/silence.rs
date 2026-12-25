//! Silence analysis for Edit ▸ Remove Silence: a 10 ms RMS envelope of a clip's audio and the
//! ranges below a threshold, padded so speech onsets and tails are never clipped.
//!
//! Everything is in *media seconds* (the clip's source time); the caller maps ranges into comp
//! time. The envelope stores raw per-window levels and may have holes (windows not decoded yet,
//! `NaN`), so a file is analysed only where its clips use it and later requests fill the rest.

/// Envelope window length (seconds).
pub const HOP: f64 = 0.010;
/// Levels at or below this are digital silence (dBFS).
pub const FLOOR_DB: f32 = -96.0;
/// Smoothing applied before thresholding (windows; 5 × 10 ms = 50 ms, centred).
const SMOOTH: usize = 5;

/// Per-window RMS level (dBFS) of a mono signal, `HOP` seconds per window from media time 0.
/// `NaN` marks windows not analysed yet.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Envelope {
    pub db: Vec<f32>,
    /// Zero crossings per second of each window (`NaN`: not analysed): low for voiced sounds
    /// (a held "uhh"), high for breaths and fricatives. Remove Filler Words reads it.
    pub zcr: Vec<f32>,
}

/// Zero crossings per second of one window at `rate` Hz.
pub fn window_zcr(samples: &[f32], rate: u32) -> f32 {
    if samples.len() < 2 {
        return 0.0;
    }
    let n = samples.windows(2).filter(|w| (w[0] >= 0.0) != (w[1] >= 0.0)).count();
    n as f32 * rate as f32 / (samples.len() - 1) as f32
}

/// The level (dBFS) of one window of samples.
pub fn window_db(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return FLOOR_DB;
    }
    let p = samples.iter().map(|s| (*s as f64) * (*s as f64)).sum::<f64>() / samples.len() as f64;
    if p <= 1e-12 { FLOOR_DB } else { ((10.0 * p.log10()) as f32).max(FLOOR_DB) }
}

impl Envelope {
    /// Window index of media time `t` (seconds), floor.
    pub fn index(t: f64) -> usize {
        // The epsilon keeps 2.5 s at window 250 (2.5 / 0.01 is 249.999… in floating point).
        (t.max(0.0) / HOP + 1e-6).floor() as usize
    }

    /// Write the levels of mono `samples` (at `rate` Hz) starting at media time `start`
    /// (rounded down to a window).
    pub fn fill(&mut self, start: f64, samples: &[f32], rate: u32) {
        let i0 = Self::index(start);
        // Window edges by absolute sample position: at rates where a window isn't a whole
        // number of samples (22.05 kHz) consecutive chunks still cover every window.
        let edge = |k: usize| (k as f64 * HOP * rate as f64).round() as usize;
        let mut k = 0;
        while rate > 0 && edge(k + 1) > edge(k) {
            let Some(w) = samples.get(edge(k)..edge(k + 1)) else { break };
            if self.db.len() <= i0 + k {
                self.db.resize(i0 + k + 1, f32::NAN);
            }
            if self.zcr.len() < self.db.len() {
                self.zcr.resize(self.db.len(), f32::NAN);
            }
            self.db[i0 + k] = window_db(w);
            self.zcr[i0 + k] = window_zcr(w, rate);
            k += 1;
        }
    }

    /// The window spans of `[a, b)` (media seconds) not analysed yet, as (start, end) seconds.
    pub fn missing(&self, a: f64, b: f64) -> Vec<(f64, f64)> {
        let (i0, i1) = (Self::index(a), Self::index(b.max(a)) + 1);
        let mut out: Vec<(f64, f64)> = vec![];
        let mut run: Option<usize> = None;
        for i in i0..i1 {
            let have = self.db.get(i).is_some_and(|v| !v.is_nan());
            match (have, run) {
                (false, None) => run = Some(i),
                (true, Some(r)) => {
                    out.push((r as f64 * HOP, i as f64 * HOP));
                    run = None;
                }
                _ => {}
            }
        }
        if let Some(r) = run {
            out.push((r as f64 * HOP, i1 as f64 * HOP));
        }
        out
    }

    /// Smoothed levels of windows `i0 .. i1` (missing windows count as silence).
    fn smoothed(&self, i0: usize, i1: usize) -> Vec<f32> {
        let raw = |i: usize| self.db.get(i).copied().filter(|v| !v.is_nan()).unwrap_or(FLOOR_DB);
        let half = SMOOTH / 2;
        (i0..i1)
            .map(|i| {
                // Average power, not dB: one loud window in a quiet run still counts.
                let lo = i.saturating_sub(half).max(i0);
                let hi = (i + half + 1).min(i1);
                let p: f64 = (lo..hi).map(|k| 10f64.powf(raw(k) as f64 / 10.0)).sum::<f64>() / (hi - lo).max(1) as f64;
                if p <= 1e-12 { FLOOR_DB } else { ((10.0 * p.log10()) as f32).max(FLOOR_DB) }
            })
            .collect()
    }

    /// Histogram of the smoothed levels over `[a, b)`: `bins` buckets from `lo` to 0 dBFS.
    pub fn histogram(&self, a: f64, b: f64, lo: f32, bins: usize) -> Vec<u32> {
        let mut h = vec![0u32; bins.max(1)];
        let n = h.len();
        for v in self.smoothed(Self::index(a), Self::index(b.max(a))) {
            let f = ((v - lo) / -lo).clamp(0.0, 0.999_999);
            h[(f * n as f32) as usize] += 1;
        }
        h
    }
}

/// Remove Silence settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilenceOpts {
    /// Windows below this level (dBFS) are silence.
    pub threshold_db: f32,
    /// Shorter quiet stretches are pauses inside speech and stay.
    pub min_silence: f64,
    /// Kept before a speech onset (the end of a silence).
    pub pad_before: f64,
    /// Kept after speech ends (the start of a silence).
    pub pad_after: f64,
    /// Kept pieces shorter than this between two cuts are cut too (clicks, breaths).
    pub min_keep: f64,
}

impl Default for SilenceOpts {
    fn default() -> Self {
        SilenceOpts { threshold_db: -40.0, min_silence: 0.5, pad_before: 0.10, pad_after: 0.15, min_keep: 0.3 }
    }
}

/// The ranges to cut inside media `[a, b)` (seconds): quiet stretches of at least
/// `min_silence`, shrunk by the padding on each side that touches speech (a silence at the
/// span's start or end has no speech there, so it is cut up to the edge).
pub fn silent_ranges(env: &Envelope, a: f64, b: f64, o: &SilenceOpts) -> Vec<(f64, f64)> {
    // NaN bounds compare false both ways: nothing to cut.
    if b.partial_cmp(&a) != Some(std::cmp::Ordering::Greater) {
        return vec![];
    }
    let (i0, i1) = (Envelope::index(a), Envelope::index(b));
    let lv = env.smoothed(i0, i1);
    let mut quiet: Vec<(f64, f64)> = vec![];
    let mut run: Option<usize> = None;
    for (k, v) in lv.iter().enumerate() {
        let q = *v < o.threshold_db;
        match (q, run) {
            (true, None) => run = Some(k),
            (false, Some(r)) => {
                quiet.push(((i0 + r) as f64 * HOP, (i0 + k) as f64 * HOP));
                run = None;
            }
            _ => {}
        }
    }
    if let Some(r) = run {
        quiet.push(((i0 + r) as f64 * HOP, b));
    }
    pad_quiet(quiet, a, b, o)
}

/// Remove Silence's "Based on: transcript gaps": the pauses between transcribed words (media
/// seconds, sorted `words` spans) in `[a, b)`, padded like [`silent_ranges`].
pub fn gap_ranges(words: &[(f64, f64)], a: f64, b: f64, o: &SilenceOpts) -> Vec<(f64, f64)> {
    if b.partial_cmp(&a) != Some(std::cmp::Ordering::Greater) {
        return vec![];
    }
    let mut quiet = vec![];
    let mut t = a;
    for &(w0, w1) in words.iter().filter(|w| w.1 > a && w.0 < b) {
        if w0 > t {
            quiet.push((t, w0));
        }
        t = t.max(w1);
    }
    if b > t {
        quiet.push((t, b));
    }
    pad_quiet(quiet, a, b, o)
}

/// Quiet stretches → cuts: long enough, padded (not at the span's ends), close ones merged.
fn pad_quiet(quiet: Vec<(f64, f64)>, a: f64, b: f64, o: &SilenceOpts) -> Vec<(f64, f64)> {
    let mut out: Vec<(f64, f64)> = vec![];
    for (s0, s1) in quiet {
        let (s0, s1) = (s0.max(a), s1.min(b));
        if s1 - s0 < o.min_silence {
            continue;
        }
        let lead = s0 <= a + 1e-9;
        let tail = s1 >= b - 1e-9;
        let c0 = if lead { a } else { s0 + o.pad_after.max(0.0) };
        let c1 = if tail { b } else { s1 - o.pad_before.max(0.0) };
        if c1 > c0 + 1e-9 {
            out.push((c0, c1));
        }
    }
    merge_close(out, o.min_keep, a, b)
}

/// Merge cuts separated by less than `min_keep`; a piece shorter than that left at either end
/// of `[a, b)` is cut too.
pub fn merge_close(mut v: Vec<(f64, f64)>, min_keep: f64, a: f64, b: f64) -> Vec<(f64, f64)> {
    v.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: Vec<(f64, f64)> = vec![];
    for (c0, c1) in v {
        match out.last_mut() {
            Some(last) if c0 - last.1 < min_keep => last.1 = last.1.max(c1),
            _ => out.push((c0, c1)),
        }
    }
    if let Some(f) = out.first_mut()
        && f.0 > a
        && f.0 - a < min_keep
    {
        f.0 = a;
    }
    if let Some(l) = out.last_mut()
        && l.1 < b
        && b - l.1 < min_keep
    {
        l.1 = b;
    }
    out
}

/// Total length of `ranges`.
pub fn total(ranges: &[(f64, f64)]) -> f64 {
    ranges.iter().map(|(a, b)| (b - a).max(0.0)).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcript_gaps_are_cut_with_padding() {
        let o = SilenceOpts::default();
        let words = [(0.5, 1.0), (1.1, 2.0), (3.0, 3.5), (3.6, 4.0)];
        let r = gap_ranges(&words, 0.0, 6.0, &o);
        // The lead-in (from the clip start), the second-long pause padded, and the tail.
        assert_eq!(r.len(), 3, "{r:?}");
        assert_eq!(r[0], (0.0, 0.4));
        assert!((r[1].0 - 2.15).abs() < 1e-9 && (r[1].1 - 2.9).abs() < 1e-9, "{r:?}");
        assert_eq!(r[2].1, 6.0);
    }

    #[test]
    fn one_second_chunks_cover_every_window_at_22050_hz() {
        let mut e = Envelope::default();
        for s in 0..3 {
            e.fill(s as f64, &vec![0.1f32; 22_050], 22_050);
        }
        assert_eq!(e.db.len(), 300);
        assert!(e.missing(0.0, 2.99).is_empty(), "{:?}", e.missing(0.0, 2.99));
    }

    const RATE: u32 = 16_000;

    /// A tone at `db` dBFS (peak ≈ RMS × √2) for each (seconds, dB) segment.
    fn signal(segments: &[(f64, f32)]) -> Vec<f32> {
        let mut out = vec![];
        for (secs, db) in segments {
            let amp = 10f32.powf(*db / 20.0) * std::f32::consts::SQRT_2;
            let n = (secs * RATE as f64) as usize;
            for i in 0..n {
                out.push(amp * (i as f32 * 0.3).sin());
            }
        }
        out
    }

    fn env_of(s: &[f32]) -> Envelope {
        let mut e = Envelope::default();
        e.fill(0.0, s, RATE);
        e
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 0.03
    }

    #[test]
    fn window_levels_match_the_tone() {
        let s = signal(&[(0.1, -20.0)]);
        let e = env_of(&s);
        assert!(e.db.iter().all(|v| (v + 20.0).abs() < 0.5), "{:?}", &e.db[..3]);
        assert_eq!(window_db(&[0.0; 160]), FLOOR_DB);
    }

    #[test]
    fn gaps_below_the_threshold_are_cut_with_padding() {
        // speech 1 s, gap 1 s at -60, speech 1 s, gap 0.3 s (too short), speech 1 s.
        let s = signal(&[(1.0, -20.0), (1.0, -60.0), (1.0, -20.0), (0.3, -60.0), (1.0, -20.0)]);
        let e = env_of(&s);
        let r = silent_ranges(&e, 0.0, 4.3, &SilenceOpts::default());
        assert_eq!(r.len(), 1, "{r:?}");
        assert!(close(r[0].0, 1.15) && close(r[0].1, 1.9), "{r:?}");
        // A -50 dB threshold doesn't see a -45 dB gap; -40 does.
        let s = signal(&[(1.0, -20.0), (1.0, -45.0), (1.0, -20.0)]);
        let e = env_of(&s);
        assert!(silent_ranges(&e, 0.0, 3.0, &SilenceOpts { threshold_db: -50.0, ..Default::default() }).is_empty());
        assert_eq!(silent_ranges(&e, 0.0, 3.0, &SilenceOpts::default()).len(), 1);
    }

    #[test]
    fn silence_at_the_edges_is_cut_to_the_edge() {
        let s = signal(&[(0.8, -70.0), (1.0, -20.0), (0.7, -70.0)]);
        let e = env_of(&s);
        let r = silent_ranges(&e, 0.0, 2.5, &SilenceOpts::default());
        assert_eq!(r.len(), 2, "{r:?}");
        assert!(close(r[0].0, 0.0) && close(r[0].1, 0.7), "{r:?}");
        assert!(close(r[1].0, 1.95) && close(r[1].1, 2.5), "{r:?}");
    }

    #[test]
    fn short_kept_pieces_between_cuts_are_cut_too() {
        // A 50 ms click between two long silences: its padded piece (300 ms) is under 0.4 s.
        let s = signal(&[(1.0, -20.0), (1.0, -70.0), (0.05, -20.0), (1.0, -70.0), (1.0, -20.0)]);
        let e = env_of(&s);
        let o = SilenceOpts { min_keep: 0.4, ..Default::default() };
        let r = silent_ranges(&e, 0.0, 4.05, &o);
        assert_eq!(r.len(), 1, "{r:?}");
        assert!(close(r[0].0, 1.15) && close(r[0].1, 2.95), "{r:?}");
    }

    #[test]
    fn missing_spans_and_partial_fills() {
        let mut e = Envelope::default();
        assert_eq!(e.missing(0.0, 1.0).len(), 1);
        e.fill(0.5, &signal(&[(0.5, -20.0)]), RATE);
        let m = e.missing(0.0, 1.0);
        assert_eq!(m.len(), 2, "{m:?}");
        assert!(close(m[0].0, 0.0) && close(m[0].1, 0.5));
        assert!(close(m[1].0, 1.0));
        // Unanalysed windows read as silence.
        let o = SilenceOpts { min_silence: 0.3, ..Default::default() };
        assert_eq!(silent_ranges(&e, 0.0, 1.0, &o).len(), 1);
    }

    #[test]
    fn histogram_counts_every_window() {
        let e = env_of(&signal(&[(1.0, -20.0), (1.0, -70.0)]));
        let h = e.histogram(0.0, 2.0, -90.0, 30);
        assert_eq!(h.iter().sum::<u32>() as usize, 200);
    }
}

//! An energy voice-activity detector and the chunk map that undoes it.
//!
//! The recogniser only hears the speech: quiet stretches of at least 300 ms are cut out, the
//! speech regions (padded by 200 ms) are joined into one stream, and every time the recogniser
//! reports in that stream is mapped back to the original audio (faster-whisper's `vad_filter` +
//! `restore_speech_timestamps`, with an energy detector in place of the Silero network). Long
//! silences otherwise make Whisper invent text and waste 30 s windows.
//!
//! The level is a 10 ms RMS envelope smoothed over 50 ms (the same measure as Edit ▸ Remove
//! Silence, `captions::silence`); the threshold adapts to the clip: 10 dB above its noise floor
//! (the 10th percentile of the levels) but at least 45 dB below its loud parts (99th
//! percentile), never closer than 30 dB to them and never below −75 dBFS.

/// Envelope window (10 ms at 16 kHz).
const HOP: usize = 160;
/// Smoothing (windows, centred).
const SMOOTH: usize = 5;
const FLOOR_DB: f32 = -96.0;

/// VAD settings (seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VadOptions {
    /// Quiet stretches shorter than this stay (pauses inside speech).
    pub min_silence: f64,
    /// Kept around each speech region.
    pub pad: f64,
    /// Louder bursts shorter than this are clicks, not speech.
    pub min_speech: f64,
}

impl Default for VadOptions {
    fn default() -> Self {
        VadOptions { min_silence: 0.3, pad: 0.2, min_speech: 0.05 }
    }
}

fn window_db(w: &[f32]) -> f32 {
    if w.is_empty() {
        return FLOOR_DB;
    }
    let p = w.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>() / w.len() as f64;
    if p <= 1e-12 { FLOOR_DB } else { ((10.0 * p.log10()) as f32).max(FLOOR_DB) }
}

/// Smoothed 10 ms levels (dBFS) of 16 kHz `x`.
pub fn envelope(x: &[f32]) -> Vec<f32> {
    let raw: Vec<f32> = x.chunks(HOP).map(window_db).collect();
    let h = SMOOTH / 2;
    (0..raw.len())
        .map(|i| {
            let lo = i.saturating_sub(h);
            let hi = (i + h + 1).min(raw.len());
            let s = raw.get(lo..hi).unwrap_or(&[]);
            if s.is_empty() { FLOOR_DB } else { s.iter().sum::<f32>() / s.len() as f32 }
        })
        .collect()
}

fn percentile(sorted: &[f32], p: f64) -> f32 {
    if sorted.is_empty() {
        return FLOOR_DB;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted.get(i).copied().unwrap_or(FLOOR_DB)
}

/// The speech threshold (dBFS) for an envelope.
pub fn threshold(env: &[f32]) -> f32 {
    let mut s: Vec<f32> = env.iter().copied().filter(|v| *v > FLOOR_DB).collect();
    s.sort_by(f32::total_cmp);
    if s.is_empty() {
        return 0.0;
    }
    let floor = percentile(&s, 0.10);
    let peak = percentile(&s, 0.99);
    (floor + 10.0).max(peak - 45.0).min(peak - 30.0).max(-75.0)
}

/// Speech regions of 16 kHz `x` as sample ranges (sorted, padded, not overlapping).
pub fn speech_regions(x: &[f32], o: &VadOptions) -> Vec<(usize, usize)> {
    let env = envelope(x);
    let thr = threshold(&env);
    let rate = (HOP * 100) as f64;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (i, v) in env.iter().enumerate() {
        match (*v >= thr, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                runs.push((s, i));
                start = None;
            }
            _ => {}
        }
    }
    if let Some(s) = start {
        runs.push((s, env.len()));
    }
    // Join runs separated by short pauses, then drop clicks.
    let min_gap = (o.min_silence * 100.0).round() as usize;
    let mut joined: Vec<(usize, usize)> = Vec::new();
    for r in runs {
        match joined.last_mut() {
            Some(last) if r.0.saturating_sub(last.1) < min_gap => last.1 = r.1,
            _ => joined.push(r),
        }
    }
    let min_len = (o.min_speech * 100.0).round() as usize;
    let pad = (o.pad * rate).round() as usize;
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (a, b) in joined.into_iter().filter(|(a, b)| b - a >= min_len.max(1)) {
        let (a, b) = ((a * HOP).saturating_sub(pad), (b * HOP + pad).min(x.len()));
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// Maps times in the joined speech stream back to the original audio (faster-whisper's
/// `SpeechTimestampsMap`).
#[derive(Clone, Debug, PartialEq)]
pub struct ChunkMap {
    /// End of each region in stream samples.
    chunk_end: Vec<usize>,
    /// Silence removed before each region (seconds).
    silence_before: Vec<f64>,
}

impl ChunkMap {
    /// The end of each speech region in the joined stream (samples), in order.
    pub fn ends(&self) -> &[usize] {
        &self.chunk_end
    }

    /// The identity (no VAD): one region covering everything.
    pub fn identity(len: usize) -> ChunkMap {
        ChunkMap { chunk_end: vec![len], silence_before: vec![0.0] }
    }

    pub fn new(regions: &[(usize, usize)]) -> ChunkMap {
        let mut prev_end = 0usize;
        let mut silent = 0usize;
        let mut m = ChunkMap { chunk_end: Vec::new(), silence_before: Vec::new() };
        for &(a, b) in regions {
            silent += a.saturating_sub(prev_end);
            prev_end = b;
            m.chunk_end.push(b.saturating_sub(silent));
            m.silence_before.push(silent as f64 / 16_000.0);
        }
        if m.chunk_end.is_empty() {
            return ChunkMap::identity(0);
        }
        m
    }

    /// The region of stream time `t` (`is_end`: a time exactly at a region's end belongs to it).
    pub fn chunk_index(&self, t: f64, is_end: bool) -> usize {
        let sample = (t * 16_000.0).max(0.0) as usize;
        if is_end && let Some(i) = self.chunk_end.iter().position(|e| *e == sample) {
            return i;
        }
        let i = self.chunk_end.partition_point(|e| *e <= sample);
        i.min(self.chunk_end.len().saturating_sub(1))
    }

    /// Stream time `t` in the original audio (`chunk`: the region to use, else found from `t`).
    pub fn original(&self, t: f64, chunk: Option<usize>, is_end: bool) -> f64 {
        let c = chunk.unwrap_or_else(|| self.chunk_index(t, is_end));
        let before = self.silence_before.get(c).copied().unwrap_or(0.0);
        ((before + t) * 100.0).round() / 100.0
    }
}

/// The speech of `x` joined into one stream, and its map (`vad` false: all of `x`).
pub fn collect(x: &[f32], vad: Option<&VadOptions>) -> (Vec<f32>, ChunkMap) {
    collect_with(x, vad, None)
}

/// [`collect`] with the speech `regions` already found (the neural detector's,
/// `super::silero`); `None`: this file's energy detector finds them.
pub fn collect_with(x: &[f32], vad: Option<&VadOptions>, regions: Option<&[(usize, usize)]>) -> (Vec<f32>, ChunkMap) {
    let Some(o) = vad else { return (x.to_vec(), ChunkMap::identity(x.len())) };
    let regions = match regions {
        Some(r) => r.iter().map(|&(a, b)| (a.min(x.len()), b.min(x.len()))).filter(|(a, b)| b > a).collect(),
        None => speech_regions(x, o),
    };
    let mut stream = Vec::with_capacity(regions.iter().map(|(a, b)| b - a).sum());
    for &(a, b) in &regions {
        stream.extend_from_slice(x.get(a..b).unwrap_or(&[]));
    }
    (stream, ChunkMap::new(&regions))
}

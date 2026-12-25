//! Loudness measurement (ITU-R BS.1770-4 / EBU R128) and a true-peak limiter. Pure Rust, `std` only.
//!
//! This is the one shared implementation: the preview meter and Analyze Loudness, export
//! normalisation, the Limiter effect and `audio.normalize` all use it.
//!
//! # API
//! - [`LoudnessMeter`]: `new(rate, channels, dual_mono)`, [`push`](LoudnessMeter::push) (interleaved
//!   `f32`, any block size), [`snapshot`](LoudnessMeter::snapshot), [`reset`](LoudnessMeter::reset).
//!   A [`Snapshot`] holds momentary (400 ms), short-term (3 s) and integrated loudness in LUFS, the
//!   loudness range in LU, the true peak in dBTP and the sample peak in dBFS. A value that is
//!   undefined (not enough audio yet, silence, everything under the gates) is `None`: never `-inf`,
//!   never NaN, and `null` in JSON.
//! - [`TruePeak`]: the BS.1770-4 Annex 2 oversampling peak detector the meter and the limiter share.
//! - [`TruePeakLimiter`]: a streaming lookahead limiter that holds a true-peak ceiling.
//! - [`k_weighting`], [`BiquadCoeffs`]: the K-weighting filter at any sample rate.
//! - [`flush`]: the denormal guard every recursive filter in the audio code should use.
//!
//! # Mono is measured as dual-mono
//! A mono signal is a single channel with weight G = 2.0 (+3.01 dB) when `dual_mono` is true, so a
//! mono export and a stereo export of the same mix get the same normalisation gain. With
//! `dual_mono: false` the BS.1770 single-channel rule applies (G = 1.0). For two channels the flag
//! is ignored (L and R have G = 1.0). More than two channels are refused: the mixer is stereo.
//!
//! # Method
//! - Each channel runs through two f64 biquads: the Table 1 high shelf and the Table 2 RLB
//!   high-pass. At 48 kHz the tables' values are used as they are; at any other rate they are
//!   derived with the published bilinear form (see [`k_weighting`] for the one normalisation).
//! - The signal is cut into 100 ms chunks (a chunk ends at sample `round(k * rate / 10)`, so the grid
//!   is exact at every rate and does not depend on how the caller splits its blocks). A chunk keeps
//!   its weighted energy sum. Momentary = the last 4 chunks, short-term = the last 30, both updated
//!   every 100 ms. Loudness of a window is `-0.691 + 10 log10(sum of G * mean square)`.
//! - Integrated: 400 ms blocks at a 100 ms hop, absolute gate -70 LUFS, relative gate 10 LU below the
//!   energy mean of the blocks that pass the absolute gate.
//! - Loudness range (EBU Tech 3342): the short-term values at the 100 ms hop, absolute gate -70 LUFS,
//!   relative gate 20 LU below their energy mean, `P95 - P10` by nearest rank.
//! - True peak: 4x oversampling below 96 kHz, 2x from 96 kHz to under 192 kHz, none from 192 kHz.
//!
//! The meter and the limiter are deterministic: any split of the input into blocks gives
//! bit-identical results.

use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fmt;

/// The lowest sample rate the meter and the limiter accept.
pub const MIN_SAMPLE_RATE: u32 = 8_000;

/// BS.1770 offset in `-0.691 + 10 log10(...)`.
const LUFS_OFFSET: f64 = -0.691;
/// The absolute gate of the integrated loudness and of the loudness range.
const ABSOLUTE_GATE_LUFS: f64 = -70.0;
/// A window energy at or below this (about -200 LUFS) counts as silence: its loudness is `None`.
const SILENCE_ENERGY: f64 = 1.0e-20;
/// Window sizes in 100 ms chunks.
const MOMENTARY_CHUNKS: usize = 4;
const SHORT_TERM_CHUNKS: usize = 30;

/// Why a meter, detector or limiter could not be built.
#[derive(Clone, Debug, PartialEq)]
pub enum LoudnessError {
    /// A channel count this module does not handle.
    Channels(u16),
    /// A sample rate under [`MIN_SAMPLE_RATE`].
    SampleRate(u32),
    /// A limiter parameter outside its range.
    Parameter(&'static str),
}

impl fmt::Display for LoudnessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoudnessError::Channels(n) => write!(f, "unsupported channel count {n}"),
            LoudnessError::SampleRate(r) => write!(f, "unsupported sample rate {r} Hz (the minimum is {MIN_SAMPLE_RATE} Hz)"),
            LoudnessError::Parameter(what) => write!(f, "invalid limiter parameter: {what}"),
        }
    }
}

impl std::error::Error for LoudnessError {}

/// Flush a recursive filter's state to zero once it is below 1e-30, so a decaying tail never runs in
/// the (very slow) denormal range. Call it on every state variable after each step.
#[inline]
pub(crate) fn flush(x: f64) -> f64 {
    if x.abs() < 1.0e-30 { 0.0 } else { x }
}

/// An `f32` sample as `f64`, with NaN and infinity read as silence so one bad sample never poisons a
/// filter state for good.
#[inline]
fn sane(x: f32) -> f64 {
    if x.is_finite() { x as f64 } else { 0.0 }
}

/// Loudness of a window energy in LUFS, `None` for silence.
fn lufs(energy: f64) -> Option<f64> {
    if energy.is_finite() && energy > SILENCE_ENERGY { Some(LUFS_OFFSET + 10.0 * energy.log10()) } else { None }
}

fn db(linear: f64) -> Option<f64> {
    if linear.is_finite() && linear > 0.0 { Some(20.0 * linear.log10()) } else { None }
}

/// The energy a block must exceed to pass the absolute gate.
fn absolute_gate_energy() -> f64 {
    10f64.powf((ABSOLUTE_GATE_LUFS - LUFS_OFFSET) / 10.0)
}

// ---------------------------------------------------------------------------------------------
// K-weighting
// ---------------------------------------------------------------------------------------------

/// One biquad: `y = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2) x`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadCoeffs {
    pub b: [f64; 3],
    pub a: [f64; 2],
}

impl BiquadCoeffs {
    /// Magnitude response in dB at `freq_hz` for a signal sampled at `rate_hz`.
    pub fn magnitude_db(&self, freq_hz: f64, rate_hz: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * freq_hz / rate_hz;
        let (c1, s1) = (w.cos(), w.sin());
        let (c2, s2) = ((2.0 * w).cos(), (2.0 * w).sin());
        let nr = self.b[0] + self.b[1] * c1 + self.b[2] * c2;
        let ni = -(self.b[1] * s1 + self.b[2] * s2);
        let dr = 1.0 + self.a[0] * c1 + self.a[1] * c2;
        let di = -(self.a[0] * s1 + self.a[1] * s2);
        10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).log10()
    }
}

/// BS.1770-4 Table 1 (stage 1, the high shelf) at 48 kHz.
pub const SHELF_48K: BiquadCoeffs = BiquadCoeffs { b: [1.53512485958697, -2.69169618940638, 1.19839281085285], a: [-1.69065929318241, 0.73248077421585] };
/// BS.1770-4 Table 2 (stage 2, the RLB high-pass) at 48 kHz.
pub const HIGHPASS_48K: BiquadCoeffs = BiquadCoeffs { b: [1.0, -2.0, 1.0], a: [-1.99004745483398, 0.99007225036621] };

const SHELF_F0: f64 = 1681.974450955533;
const SHELF_GAIN_DB: f64 = 3.999843853973347;
const SHELF_Q: f64 = 0.7071752369554196;
const HIGHPASS_F0: f64 = 38.13547087602444;
const HIGHPASS_Q: f64 = 0.5003270373238773;

/// The stage 1 shelf derived for `rate` with the published bilinear form.
fn derive_shelf(rate: f64) -> BiquadCoeffs {
    let k = (std::f64::consts::PI * SHELF_F0 / rate).tan();
    let vh = 10f64.powf(SHELF_GAIN_DB / 20.0);
    let vb = vh.powf(0.4996667741545416);
    let a0 = 1.0 + k / SHELF_Q + k * k;
    BiquadCoeffs {
        b: [(vh + vb * k / SHELF_Q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / SHELF_Q + k * k) / a0],
        a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / SHELF_Q + k * k) / a0],
    }
}

/// `1 + K/Q + K^2` of the stage 2 high-pass at `rate`.
fn highpass_a0(rate: f64) -> f64 {
    let k = (std::f64::consts::PI * HIGHPASS_F0 / rate).tan();
    1.0 + k / HIGHPASS_Q + k * k
}

/// The stage 2 high-pass derived for `rate`. Its numerator is `[1, -2, 1]` times `a0(48 kHz) / a0(rate)`:
/// the table keeps the numerator unnormalised, which makes the passband gain follow `a0(rate)` (0.05 dB
/// higher at 22.05 kHz than at 48 kHz). Scaling it cancels that, so every rate reads like the 48 kHz
/// table filter. At 48 kHz the factor is exactly 1.
fn derive_highpass(rate: f64) -> BiquadCoeffs {
    let k = (std::f64::consts::PI * HIGHPASS_F0 / rate).tan();
    let a0 = 1.0 + k / HIGHPASS_Q + k * k;
    let s = highpass_a0(48_000.0) / a0;
    BiquadCoeffs { b: [s, -2.0 * s, s], a: [2.0 * (k * k - 1.0) / a0, (1.0 - k / HIGHPASS_Q + k * k) / a0] }
}

/// The derivation at any rate, tables not used (a test compares it with them at 48 kHz).
pub fn derive_k_weighting(rate_hz: u32) -> [BiquadCoeffs; 2] {
    let r = rate_hz as f64;
    [derive_shelf(r), derive_highpass(r)]
}

/// The K-weighting filter pair `[shelf, high-pass]` for a sample rate: the BS.1770-4 tables at
/// 48 kHz, the bilinear derivation elsewhere.
pub fn k_weighting(rate_hz: u32) -> [BiquadCoeffs; 2] {
    if rate_hz == 48_000 { [SHELF_48K, HIGHPASS_48K] } else { derive_k_weighting(rate_hz) }
}

/// A transposed direct form II biquad in f64 with denormal flushing.
#[derive(Clone, Copy, Debug)]
struct Biquad {
    c: BiquadCoeffs,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn new(c: BiquadCoeffs) -> Self {
        Biquad { c, z1: 0.0, z2: 0.0 }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        let y = self.c.b[0] * x + self.z1;
        let z1 = self.c.b[1] * x - self.c.a[0] * y + self.z2;
        let z2 = self.c.b[2] * x - self.c.a[1] * y;
        // Flush the two state variables together: zeroing one while the other is still above the
        // threshold kicks the high-pass (poles near 1) into a limit cycle around 1e-30 that never ends.
        if flush(z1) == 0.0 && flush(z2) == 0.0 {
            self.z1 = 0.0;
            self.z2 = 0.0;
        } else {
            self.z1 = z1;
            self.z2 = z2;
        }
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// The two K-weighting stages of one channel.
#[derive(Clone, Copy, Debug)]
struct KFilter {
    shelf: Biquad,
    highpass: Biquad,
}

impl KFilter {
    fn new(rate: u32) -> Self {
        let [s, h] = k_weighting(rate);
        KFilter { shelf: Biquad::new(s), highpass: Biquad::new(h) }
    }

    #[inline]
    fn step(&mut self, x: f64) -> f64 {
        self.highpass.step(self.shelf.step(x))
    }

    fn reset(&mut self) {
        self.shelf.reset();
        self.highpass.reset();
    }
}

// ---------------------------------------------------------------------------------------------
// True peak
// ---------------------------------------------------------------------------------------------

/// Taps per polyphase branch of the interpolator (BS.1770-4 Annex 2 shows 12 or more; its 48 tap
/// 4x example is 12 per phase).
const TP_TAPS: usize = 32;

/// The oversampling factor BS.1770-4 asks for: 4x below 96 kHz, 2x from 96 kHz, none from 192 kHz.
pub fn oversampling_factor(rate_hz: u32) -> usize {
    if rate_hz < 96_000 {
        4
    } else if rate_hz < 192_000 {
        2
    } else {
        1
    }
}

fn blackman(u: f64) -> f64 {
    let p = std::f64::consts::PI * u;
    0.42 + 0.5 * p.cos() + 0.08 * (2.0 * p).cos()
}

fn sinc(t: f64) -> f64 {
    if t.abs() < 1.0e-12 {
        1.0
    } else {
        let p = std::f64::consts::PI * t;
        p.sin() / p
    }
}

/// The polyphase branches `1..factor` (branch 0 is the input sample itself), oldest tap first, each
/// normalised to unit gain at DC. The branch for fraction `p/factor` interpolates between the
/// samples `TP_TAPS/2 - 1` and `TP_TAPS/2` taps from the oldest.
fn interpolator(factor: usize) -> Vec<f64> {
    let half = TP_TAPS / 2;
    let mut coef = Vec::with_capacity(factor.saturating_sub(1) * TP_TAPS);
    for p in 1..factor {
        let frac = p as f64 / factor as f64;
        let start = coef.len();
        let mut sum = 0.0;
        for i in 0..TP_TAPS {
            let j = i as f64 - (half as f64 - 1.0);
            let t = frac - j;
            let c = sinc(t) * blackman(t / half as f64);
            sum += c;
            coef.push(c);
        }
        for c in &mut coef[start..] {
            *c /= sum;
        }
    }
    coef
}

/// A streaming true-peak detector (BS.1770-4 Annex 2): a polyphase windowed-sinc interpolator per
/// channel and the maximum of the oversampled values.
///
/// Each input frame yields the peak of the signal between the sample `latency()` frames ago and the
/// one after it (the interpolator needs that many samples of look-ahead), so the value of the last
/// `latency()` intervals of a stream is never seen; the running maximum also includes every raw
/// sample, so the sample peak is covered.
#[derive(Clone, Debug)]
pub struct TruePeak {
    channels: usize,
    factor: usize,
    coef: Vec<f64>,
    /// Per channel a ring of `TP_TAPS` samples written twice (at `pos` and `pos + TP_TAPS`) so that
    /// the window, oldest first, is always one contiguous slice.
    bufs: Vec<f64>,
    pos: usize,
    max_lin: f64,
    sample_max: f64,
}

impl TruePeak {
    pub fn new(rate_hz: u32, channels: u16) -> Result<Self, LoudnessError> {
        if rate_hz < MIN_SAMPLE_RATE {
            return Err(LoudnessError::SampleRate(rate_hz));
        }
        if channels == 0 {
            return Err(LoudnessError::Channels(channels));
        }
        let factor = oversampling_factor(rate_hz);
        Ok(TruePeak {
            channels: channels as usize,
            factor,
            coef: interpolator(factor),
            bufs: vec![0.0; channels as usize * 2 * TP_TAPS],
            pos: 0,
            max_lin: 0.0,
            sample_max: 0.0,
        })
    }

    /// Oversampling factor in use (4, 2 or 1).
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Frames of delay of the interpolator (0 when there is no oversampling).
    pub fn latency(&self) -> usize {
        if self.factor > 1 { TP_TAPS / 2 } else { 0 }
    }

    /// Process one frame (`channels` samples). Returns the largest oversampled magnitude (linear) of
    /// the interval that starts `latency()` frames back, over all channels.
    pub fn process_frame(&mut self, frame: &[f32]) -> f64 {
        let mut peak = 0.0f64;
        let ch = self.channels;
        if self.factor == 1 {
            for &x in frame.iter().take(ch) {
                let a = sane(x).abs();
                self.sample_max = self.sample_max.max(a);
                peak = peak.max(a);
            }
        } else {
            for (c, &x) in frame.iter().take(ch).enumerate() {
                let x = sane(x);
                self.sample_max = self.sample_max.max(x.abs());
                let base = c * 2 * TP_TAPS;
                self.bufs[base + self.pos] = x;
                self.bufs[base + self.pos + TP_TAPS] = x;
            }
            self.pos = (self.pos + 1) % TP_TAPS;
            let half = TP_TAPS / 2;
            for c in 0..ch {
                let base = c * 2 * TP_TAPS;
                let window = &self.bufs[base + self.pos..base + self.pos + TP_TAPS];
                peak = peak.max(window[half - 1].abs());
                for branch in self.coef.as_chunks::<TP_TAPS>().0 {
                    let mut acc = 0.0;
                    for (w, k) in window.iter().zip(branch) {
                        acc += w * k;
                    }
                    peak = peak.max(acc.abs());
                }
            }
        }
        self.max_lin = self.max_lin.max(peak);
        peak
    }

    /// Process interleaved samples (a trailing partial frame is ignored).
    pub fn push(&mut self, interleaved: &[f32]) {
        for frame in interleaved.chunks_exact(self.channels) {
            self.process_frame(frame);
        }
    }

    /// The highest true peak so far in dBTP (never below the sample peak), `None` for silence.
    pub fn max_dbtp(&self) -> Option<f64> {
        db(self.max_lin.max(self.sample_max))
    }

    /// The highest sample magnitude so far in dBFS, `None` for silence.
    pub fn sample_peak_dbfs(&self) -> Option<f64> {
        db(self.sample_max)
    }

    pub fn reset(&mut self) {
        self.bufs.iter_mut().for_each(|v| *v = 0.0);
        self.pos = 0;
        self.max_lin = 0.0;
        self.sample_max = 0.0;
    }
}

// ---------------------------------------------------------------------------------------------
// Meter
// ---------------------------------------------------------------------------------------------

/// What a [`LoudnessMeter`] has measured so far. Loudness in LUFS, range in LU, true peak in dBTP,
/// sample peak in dBFS; `None` when the value is undefined.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Snapshot {
    /// The last complete 400 ms window.
    pub momentary: Option<f64>,
    /// The last complete 3 s window.
    pub short_term: Option<f64>,
    /// Gated integrated loudness.
    pub integrated: Option<f64>,
    /// Loudness range (EBU Tech 3342).
    pub lra: Option<f64>,
    pub true_peak: Option<f64>,
    pub sample_peak: Option<f64>,
    pub max_momentary: Option<f64>,
    pub max_short_term: Option<f64>,
    /// Audio pushed so far, in seconds.
    pub seconds: f64,
}

/// The end of the `k`-th 100 ms chunk, as a sample count.
fn chunk_end(rate: u32, k: u64) -> u64 {
    (k * rate as u64 + 5) / 10
}

fn max_opt(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (x, None) => x,
        (None, y) => y,
    }
}

/// The streaming BS.1770-4 / EBU R128 meter. See the module docs.
#[derive(Clone, Debug)]
pub struct LoudnessMeter {
    rate: u32,
    channels: usize,
    weights: [f64; 2],
    filters: [KFilter; 2],
    true_peak: TruePeak,
    /// Sum of squared K-weighted samples per channel in the open chunk.
    acc: [f64; 2],
    chunk_frames: u64,
    chunk_len: u64,
    chunks_done: u64,
    frames: u64,
    /// The last 30 chunks: (weighted energy sum, frames).
    recent: VecDeque<(f64, u64)>,
    /// Mean energy of every 400 ms block (one per 100 ms hop) and of every 3 s window.
    blocks: Vec<f64>,
    shorts: Vec<f64>,
    momentary: Option<f64>,
    short_term: Option<f64>,
    max_momentary: Option<f64>,
    max_short_term: Option<f64>,
}

impl LoudnessMeter {
    /// A meter for interleaved `channels` (1 or 2) at `rate` Hz. `dual_mono` weights
    /// a single channel by 2.0 (+3.01 dB); it has no effect on two channels.
    pub fn new(rate: u32, channels: u16, dual_mono: bool) -> Result<Self, LoudnessError> {
        if rate < MIN_SAMPLE_RATE {
            return Err(LoudnessError::SampleRate(rate));
        }
        if channels == 0 || channels > 2 {
            return Err(LoudnessError::Channels(channels));
        }
        let mono_weight = if channels == 1 && dual_mono { 2.0 } else { 1.0 };
        Ok(LoudnessMeter {
            rate,
            channels: channels as usize,
            weights: [mono_weight, 1.0],
            filters: [KFilter::new(rate); 2],
            true_peak: TruePeak::new(rate, channels)?,
            acc: [0.0; 2],
            chunk_frames: 0,
            chunk_len: chunk_end(rate, 1),
            chunks_done: 0,
            frames: 0,
            recent: VecDeque::with_capacity(SHORT_TERM_CHUNKS + 1),
            blocks: Vec::new(),
            shorts: Vec::new(),
            momentary: None,
            short_term: None,
            max_momentary: None,
            max_short_term: None,
        })
    }

    /// Forget everything measured and start over (filters included).
    pub fn reset(&mut self) {
        self.filters.iter_mut().for_each(KFilter::reset);
        self.true_peak.reset();
        self.acc = [0.0; 2];
        self.chunk_frames = 0;
        self.chunk_len = chunk_end(self.rate, 1);
        self.chunks_done = 0;
        self.frames = 0;
        self.recent.clear();
        self.blocks.clear();
        self.shorts.clear();
        self.momentary = None;
        self.short_term = None;
        self.max_momentary = None;
        self.max_short_term = None;
    }

    /// Measure interleaved samples. Any block size gives the same result; a trailing partial frame
    /// is ignored.
    pub fn push(&mut self, interleaved: &[f32]) {
        for frame in interleaved.chunks_exact(self.channels) {
            self.true_peak.process_frame(frame);
            for (c, &x) in frame.iter().enumerate() {
                let y = self.filters[c].step(sane(x));
                self.acc[c] += y * y;
            }
            self.frames += 1;
            self.chunk_frames += 1;
            if self.chunk_frames == self.chunk_len {
                self.finish_chunk();
            }
        }
    }

    /// The energy (mean square, weighted and summed over the channels) of the last `count` chunks.
    fn window_energy(&self, count: usize) -> Option<f64> {
        if self.recent.len() < count {
            return None;
        }
        let (mut sum, mut frames) = (0.0, 0u64);
        for &(s, n) in self.recent.iter().skip(self.recent.len() - count) {
            sum += s;
            frames += n;
        }
        Some(sum / frames as f64)
    }

    fn finish_chunk(&mut self) {
        let weighted = self.acc[0] * self.weights[0] + self.acc[1] * self.weights[1];
        if self.recent.len() == SHORT_TERM_CHUNKS {
            self.recent.pop_front();
        }
        self.recent.push_back((weighted, self.chunk_frames));
        self.acc = [0.0; 2];
        self.chunks_done += 1;
        self.chunk_frames = 0;
        self.chunk_len = chunk_end(self.rate, self.chunks_done + 1) - chunk_end(self.rate, self.chunks_done);

        if let Some(e) = self.window_energy(MOMENTARY_CHUNKS) {
            self.blocks.push(e);
            self.momentary = lufs(e);
            self.max_momentary = max_opt(self.max_momentary, self.momentary);
        }
        if let Some(e) = self.window_energy(SHORT_TERM_CHUNKS) {
            self.shorts.push(e);
            self.short_term = lufs(e);
            self.max_short_term = max_opt(self.max_short_term, self.short_term);
        }
    }

    /// Everything measured so far. Integrated loudness and the range are computed from the stored
    /// 100 ms history on each call.
    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            momentary: self.momentary,
            short_term: self.short_term,
            integrated: integrated_loudness(&self.blocks),
            lra: loudness_range(&self.shorts),
            true_peak: self.true_peak.max_dbtp(),
            sample_peak: self.true_peak.sample_peak_dbfs(),
            max_momentary: self.max_momentary,
            max_short_term: self.max_short_term,
            seconds: self.frames as f64 / self.rate as f64,
        }
    }

    #[cfg(test)]
    fn filter_state_is_zero(&self) -> bool {
        self.filters.iter().all(|f| f.shelf.z1 == 0.0 && f.shelf.z2 == 0.0 && f.highpass.z1 == 0.0 && f.highpass.z2 == 0.0)
    }
}

/// BS.1770-4 gated loudness of 400 ms block energies.
fn integrated_loudness(blocks: &[f64]) -> Option<f64> {
    let abs = absolute_gate_energy();
    let (mut sum, mut n) = (0.0, 0u64);
    for &e in blocks {
        if e > abs {
            sum += e;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    // 10 LU below the energy mean of the blocks that passed the absolute gate.
    let relative = (sum / n as f64) * 0.1;
    let threshold = relative.max(abs);
    let (mut sum, mut n) = (0.0, 0u64);
    for &e in blocks {
        if e > threshold {
            sum += e;
            n += 1;
        }
    }
    if n == 0 { None } else { lufs(sum / n as f64) }
}

/// Nearest-rank percentile (`pct` in 1..=100) of an ascending slice, `None` when it is empty.
fn nearest_rank(sorted: &[f64], pct: usize) -> Option<f64> {
    let n = sorted.len();
    let rank = (pct * n).div_ceil(100).max(1).min(n);
    sorted.get(rank.checked_sub(1)?).copied()
}

/// EBU Tech 3342 loudness range of 3 s window energies taken at the 100 ms hop.
fn loudness_range(shorts: &[f64]) -> Option<f64> {
    let abs = absolute_gate_energy();
    let (mut sum, mut n) = (0.0, 0u64);
    for &e in shorts {
        if e > abs {
            sum += e;
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    // 20 LU below the energy mean of the values that passed the absolute gate.
    let threshold = ((sum / n as f64) * 0.01).max(abs);
    let mut gated: Vec<f64> = shorts.iter().copied().filter(|&e| e > threshold).collect();
    if gated.len() < 2 {
        return None;
    }
    gated.sort_by(|a, b| a.total_cmp(b));
    let high = lufs(nearest_rank(&gated, 95)?)?;
    let low = lufs(nearest_rank(&gated, 10)?)?;
    Some(high - low)
}

// ---------------------------------------------------------------------------------------------
// Limiter
// ---------------------------------------------------------------------------------------------

/// Fixed-point scale of the gain average (2^32): the average is an exact integer sum, so it never
/// drifts and is exactly 1.0 while nothing is limited.
const GAIN_SCALE: f64 = 4_294_967_296.0;
/// The limiter aims this much (about 0.017 dB) under the ceiling, so the interpolation of the gain
/// between two samples can never lift the output over the ceiling.
const CEILING_MARGIN: f64 = 0.998;

/// A streaming true-peak limiter with lookahead.
///
/// For every frame the oversampled peak (the [`TruePeak`] interpolator) gives the gain that would
/// hold the ceiling; the smallest gain over the next `lookahead` frames is taken (a monotonic-deque
/// sliding maximum of the peak, O(1) per frame), released exponentially, and averaged over the
/// lookahead (a linear attack ramp that is reached exactly when the peak arrives). One gain applies
/// to all channels. The audio is delayed by [`latency_samples`](Self::latency_samples) frames so
/// the ramp starts before the peak. Nothing allocates in [`process`](Self::process), and any split
/// of the input into blocks gives bit-identical output. While no sample comes near the ceiling the
/// output equals the delayed input exactly.
///
/// Stream use: feed blocks to `process`, then call `flush` for the tail. The output is
/// `latency_samples()` frames of silence followed by the limited signal.
#[derive(Clone, Debug)]
pub struct TruePeakLimiter {
    channels: usize,
    /// The sample rate, for [`set_release`](Self::set_release).
    rate: f64,
    ceiling: f64,
    lookahead: usize,
    delay: usize,
    release: f64,
    tp: TruePeak,
    /// The audio delay line (`delay` frames) and the next slot.
    ring: Vec<f32>,
    ring_pos: usize,
    /// Sliding-maximum deque of (step, peak) over the last `lookahead + 1` steps, as a ring.
    dq_step: Vec<u64>,
    dq_peak: Vec<f64>,
    dq_head: usize,
    dq_len: usize,
    step: u64,
    /// The released gain, and the last `lookahead + 1` of it in fixed point with their sum.
    env: f64,
    gain_ring: Vec<u64>,
    gain_pos: usize,
    gain_sum: u64,
}

impl TruePeakLimiter {
    /// `ceiling_dbtp` is the true-peak ceiling (for example -1.0); `lookahead_ms` (0 to 100 ms) is
    /// the attack and the look-ahead; `release_ms` (over 0, up to 10 s) the release time constant.
    pub fn new(rate: u32, channels: u16, ceiling_dbtp: f64, lookahead_ms: f64, release_ms: f64) -> Result<Self, LoudnessError> {
        if rate < MIN_SAMPLE_RATE {
            return Err(LoudnessError::SampleRate(rate));
        }
        if channels == 0 || channels > 8 {
            return Err(LoudnessError::Channels(channels));
        }
        if !ceiling_dbtp.is_finite() || ceiling_dbtp > 20.0 {
            return Err(LoudnessError::Parameter("ceiling must be a finite level of at most +20 dBTP"));
        }
        if !lookahead_ms.is_finite() || lookahead_ms <= 0.0 || lookahead_ms > 100.0 {
            return Err(LoudnessError::Parameter("lookahead must be over 0 and at most 100 ms"));
        }
        if !release_ms.is_finite() || release_ms <= 0.0 || release_ms > 10_000.0 {
            return Err(LoudnessError::Parameter("release must be over 0 and at most 10000 ms"));
        }
        let channels = channels as usize;
        let tp = TruePeak::new(rate, channels as u16)?;
        let lookahead = ((lookahead_ms * rate as f64 / 1000.0).round() as usize).max(1);
        let delay = lookahead + tp.latency();
        let release = 1.0 - (-1.0 / (release_ms / 1000.0 * rate as f64)).exp();
        let one = GAIN_SCALE as u64;
        Ok(TruePeakLimiter {
            channels,
            rate: rate as f64,
            ceiling: 10f64.powf(ceiling_dbtp / 20.0) * CEILING_MARGIN,
            lookahead,
            delay,
            release,
            tp,
            ring: vec![0.0; delay * channels],
            ring_pos: 0,
            dq_step: vec![0; lookahead + 2],
            dq_peak: vec![0.0; lookahead + 2],
            dq_head: 0,
            dq_len: 0,
            step: 0,
            env: 1.0,
            gain_ring: vec![one; lookahead + 1],
            gain_pos: 0,
            gain_sum: one * (lookahead as u64 + 1),
        })
    }

    /// Frames between a sample going in and coming out: the lookahead plus the interpolator's delay.
    pub fn latency_samples(&self) -> usize {
        self.delay
    }

    /// Change the true-peak ceiling (dBTP) from the next frame on, as `new` takes it.
    /// A non-finite value or one over +20 dBTP is ignored. Never reallocates.
    pub fn set_ceiling(&mut self, ceiling_dbtp: f64) {
        if ceiling_dbtp.is_finite() && ceiling_dbtp <= 20.0 {
            self.ceiling = 10f64.powf(ceiling_dbtp / 20.0) * CEILING_MARGIN;
        }
    }

    /// Change the release time constant (ms) from the next frame on, as `new` takes
    /// it. A value outside (0, 10000] ms is ignored. Never reallocates.
    pub fn set_release(&mut self, release_ms: f64) {
        if release_ms.is_finite() && release_ms > 0.0 && release_ms <= 10_000.0 {
            self.release = 1.0 - (-1.0 / (release_ms / 1000.0 * self.rate)).exp();
        }
    }

    /// Back to the start of a stream: silence in the delay line, no gain reduction.
    pub fn reset(&mut self) {
        self.tp.reset();
        self.ring.iter_mut().for_each(|v| *v = 0.0);
        self.ring_pos = 0;
        self.dq_head = 0;
        self.dq_len = 0;
        self.step = 0;
        self.env = 1.0;
        let one = GAIN_SCALE as u64;
        self.gain_ring.iter_mut().for_each(|v| *v = one);
        self.gain_pos = 0;
        self.gain_sum = one * (self.lookahead as u64 + 1);
    }

    /// Limit interleaved samples in place. The output is delayed by `latency_samples()` frames
    /// (the first frames of a stream come out as silence). A trailing partial frame is left alone.
    pub fn process(&mut self, interleaved: &mut [f32]) {
        let ch = self.channels;
        let cap = self.dq_step.len();
        let la = self.lookahead as u64;
        let den = (self.lookahead as f64 + 1.0) * GAIN_SCALE;
        for frame in interleaved.chunks_exact_mut(ch) {
            let peak = self.tp.process_frame(frame);

            // Sliding maximum of the peak over the last `lookahead + 1` steps.
            while self.dq_len > 0 && self.dq_peak[(self.dq_head + self.dq_len - 1) % cap] <= peak {
                self.dq_len -= 1;
            }
            let tail = (self.dq_head + self.dq_len) % cap;
            self.dq_step[tail] = self.step;
            self.dq_peak[tail] = peak;
            self.dq_len += 1;
            while self.dq_len > 0 && self.dq_step[self.dq_head] + la < self.step {
                self.dq_head = (self.dq_head + 1) % cap;
                self.dq_len -= 1;
            }
            let window_peak = self.dq_peak[self.dq_head];

            // Gain that holds the ceiling for the loudest peak in the window, released exponentially.
            let required = if window_peak > self.ceiling { self.ceiling / window_peak } else { 1.0 };
            let released = self.env + (1.0 - self.env) * self.release;
            self.env = required.min(released);

            // Linear attack: the mean of the last `lookahead + 1` values of that gain, as an exact
            // integer sum.
            let q = (self.env * GAIN_SCALE).round() as u64;
            self.gain_sum = self.gain_sum - self.gain_ring[self.gain_pos] + q;
            self.gain_ring[self.gain_pos] = q;
            self.gain_pos = (self.gain_pos + 1) % self.gain_ring.len();
            let gain = self.gain_sum as f64 / den;

            let base = self.ring_pos * ch;
            for (c, sample) in frame.iter_mut().enumerate() {
                let delayed = self.ring[base + c];
                self.ring[base + c] = if sample.is_finite() { *sample } else { 0.0 };
                *sample = if gain == 1.0 { delayed } else { (delayed as f64 * gain) as f32 };
            }
            self.ring_pos = (self.ring_pos + 1) % self.delay;
            self.step += 1;
        }
    }

    /// The tail of the stream: `latency_samples()` frames, interleaved. The limiter is reset after
    /// it, ready for a new stream.
    pub fn flush(&mut self) -> Vec<f32> {
        let mut tail = vec![0.0f32; self.delay * self.channels];
        self.process(&mut tail);
        self.reset();
        tail
    }

    #[cfg(test)]
    fn capacity_sum(&self) -> usize {
        self.ring.capacity() + self.dq_step.capacity() + self.dq_peak.capacity() + self.gain_ring.capacity() + self.tp.bufs.capacity() + self.tp.coef.capacity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const RATES: [u32; 2] = [48_000, 44_100];

    /// A 1 kHz sine in `channels` identical channels from `(dBFS peak, seconds)` segments; the phase
    /// runs on across the segments. `f64::NEG_INFINITY` is silence.
    fn tone(rate: u32, channels: usize, segments: &[(f64, f64)]) -> Vec<f32> {
        let mut out = Vec::new();
        let mut n = 0u64;
        for &(dbfs, secs) in segments {
            let amp = 10f64.powf(dbfs / 20.0);
            for _ in 0..(secs * rate as f64).round() as u64 {
                let v = (amp * (2.0 * PI * 1000.0 * n as f64 / rate as f64).sin()) as f32;
                for _ in 0..channels {
                    out.push(v);
                }
                n += 1;
            }
        }
        out
    }

    fn measure(rate: u32, channels: u16, dual_mono: bool, samples: &[f32]) -> Snapshot {
        let mut m = LoudnessMeter::new(rate, channels, dual_mono).unwrap();
        m.push(samples);
        m.snapshot()
    }

    fn close(value: Option<f64>, want: f64, tol: f64, what: &str) {
        let v = value.unwrap_or_else(|| panic!("{what} is None"));
        assert!((v - want).abs() <= tol, "{what}: {v} is not {want} +- {tol}");
    }

    /// A deterministic noise-like stereo signal that also engages a limiter.
    fn noise(frames: usize, amp: f32) -> Vec<f32> {
        let mut state = 0x1234_5678u32;
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let mut next = || {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            };
            let swell = 0.4 + 0.6 * ((i as f32 / 9000.0).sin().abs());
            out.push(next() * amp * swell);
            out.push(next() * amp * swell);
        }
        out
    }

    // ---- K-weighting ----------------------------------------------------------------------

    #[test]
    fn derived_coefficients_match_the_48k_table() {
        let [shelf, highpass] = derive_k_weighting(48_000);
        for (got, want) in [(shelf, SHELF_48K), (highpass, HIGHPASS_48K)] {
            for i in 0..3 {
                assert!((got.b[i] - want.b[i]).abs() < 1e-6, "b[{i}]: {} vs {}", got.b[i], want.b[i]);
            }
            for i in 0..2 {
                assert!((got.a[i] - want.a[i]).abs() < 1e-6, "a[{i}]: {} vs {}", got.a[i], want.a[i]);
            }
        }
        assert_eq!(k_weighting(48_000), [SHELF_48K, HIGHPASS_48K]);
    }

    #[test]
    fn k_weighting_matches_the_table_filter_at_other_rates() {
        let table = |f: f64| SHELF_48K.magnitude_db(f, 48_000.0) + HIGHPASS_48K.magnitude_db(f, 48_000.0);
        for rate in [22_050u32, 44_100, 96_000, 192_000] {
            let [shelf, highpass] = k_weighting(rate);
            for f in [20.0, 100.0, 1000.0, 4000.0, 10_000.0] {
                let got = shelf.magnitude_db(f, rate as f64) + highpass.magnitude_db(f, rate as f64);
                assert!((got - table(f)).abs() <= 0.05, "{rate} Hz, {f} Hz: {got} dB vs the table's {} dB", table(f));
            }
        }
        // The shelf is +0.69 dB at 1 kHz: -0.691 cancels it, which is why -23 dBFS reads -23 LUFS.
        assert!((table(1000.0) - 0.691).abs() < 0.01);
    }

    // ---- denormals ------------------------------------------------------------------------

    #[test]
    fn flush_zeroes_only_tiny_values() {
        assert_eq!(flush(1.0e-31), 0.0);
        assert_eq!(flush(-1.0e-40), 0.0);
        assert_eq!(flush(1.0e-29), 1.0e-29);
        assert_eq!(flush(-0.5), -0.5);
    }

    #[test]
    fn silence_after_a_burst_stays_fast() {
        let rate = 48_000u32;
        let burst = noise(rate as usize / 2, 0.8);
        let silence = vec![0.0f32; 2 * rate as usize * 10];

        // All filter state is exactly zero after 2 s of silence.
        let mut m = LoudnessMeter::new(rate, 2, false).unwrap();
        m.push(&burst);
        assert!(!m.filter_state_is_zero());
        m.push(&silence[..2 * 2 * rate as usize]);
        assert!(m.filter_state_is_zero(), "the K-weighting state still decays after 2 s of silence");

        // 10 s of silence after a burst costs about as much as 10 s of noise (debug builds skip the
        // timing: they are too noisy to compare).
        if !cfg!(debug_assertions) {
            let loud = noise(rate as usize * 10, 0.8);
            let mut a = LoudnessMeter::new(rate, 2, false).unwrap();
            let t0 = std::time::Instant::now();
            a.push(&loud);
            let noisy = t0.elapsed();
            let mut b = LoudnessMeter::new(rate, 2, false).unwrap();
            b.push(&burst);
            let t1 = std::time::Instant::now();
            b.push(&silence);
            let quiet = t1.elapsed();
            assert!(quiet <= noisy * 2 + std::time::Duration::from_millis(100), "silence took {quiet:?}, noise {noisy:?}");
        }
    }

    // ---- momentary, short-term, integrated -------------------------------------------------

    #[test]
    fn tech3341_case1_minus23() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(-23.0, 20.0)]));
            close(s.momentary, -23.0, 0.1, &format!("{rate} Hz momentary"));
            close(s.short_term, -23.0, 0.1, &format!("{rate} Hz short-term"));
            close(s.integrated, -23.0, 0.1, &format!("{rate} Hz integrated"));
            close(s.sample_peak, -23.0, 0.01, &format!("{rate} Hz sample peak"));
            assert!((s.seconds - 20.0).abs() < 1e-9);
        }
    }

    #[test]
    fn tech3341_case2_minus33() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(-33.0, 20.0)]));
            close(s.integrated, -33.0, 0.1, &format!("{rate} Hz integrated"));
        }
    }

    #[test]
    fn tech3341_case3_relative_gate() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0)]));
            close(s.integrated, -23.0, 0.1, &format!("{rate} Hz integrated"));
        }
    }

    #[test]
    fn tech3341_case4_both_gates() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(-72.0, 10.0), (-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0), (-72.0, 10.0)]));
            close(s.integrated, -23.0, 0.1, &format!("{rate} Hz integrated"));
        }
    }

    #[test]
    fn tech3341_case5() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(-26.0, 20.0), (-20.0, 20.1), (-26.0, 20.0)]));
            close(s.integrated, -23.0, 0.1, &format!("{rate} Hz integrated"));
        }
    }

    #[test]
    fn a_400_ms_burst_reads_in_the_momentary_window() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(f64::NEG_INFINITY, 1.0), (-20.0, 0.4), (f64::NEG_INFINITY, 1.0)]));
            close(s.max_momentary, -20.0, 0.1, &format!("{rate} Hz max momentary"));
        }
    }

    #[test]
    fn a_3_s_burst_reads_in_the_short_term_window() {
        for rate in RATES {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(f64::NEG_INFINITY, 4.0), (-20.0, 3.0), (f64::NEG_INFINITY, 1.0)]));
            close(s.max_short_term, -20.0, 0.1, &format!("{rate} Hz max short-term"));
            close(s.max_momentary, -20.0, 0.1, &format!("{rate} Hz max momentary"));
        }
    }

    #[test]
    fn windows_need_their_full_length() {
        let rate = 48_000;
        let samples = tone(rate, 2, &[(-23.0, 1.0)]);
        let s = measure(rate, 2, false, &samples);
        assert!(s.momentary.is_some());
        assert!(s.short_term.is_none() && s.max_short_term.is_none(), "1 s is not a full short-term window");
        assert!(s.integrated.is_some());
        let s = measure(rate, 2, false, &samples[..2 * 100 * 3]);
        assert!(s.momentary.is_none() && s.integrated.is_none());
    }

    // ---- edge cases ------------------------------------------------------------------------

    #[test]
    fn silence_and_very_quiet_signals_have_no_integrated_value() {
        let silent = measure(48_000, 2, false, &vec![0.0f32; 2 * 48_000 * 5]);
        assert_eq!((silent.momentary, silent.short_term, silent.integrated, silent.lra), (None, None, None, None));
        assert_eq!((silent.true_peak, silent.sample_peak), (None, None));
        let quiet = measure(48_000, 2, false, &tone(48_000, 2, &[(-80.0, 40.0)]));
        assert_eq!(quiet.integrated, None);
        assert_eq!(quiet.lra, None);
        // The window values are still reported down to a floor: -80 LUFS is a real number.
        close(quiet.momentary, -80.0, 0.2, "momentary of -80 dBFS");
    }

    fn assert_finite(s: &Snapshot) {
        for (name, v) in [
            ("momentary", s.momentary),
            ("short_term", s.short_term),
            ("integrated", s.integrated),
            ("lra", s.lra),
            ("true_peak", s.true_peak),
            ("sample_peak", s.sample_peak),
            ("max_momentary", s.max_momentary),
            ("max_short_term", s.max_short_term),
        ] {
            if let Some(v) = v {
                assert!(v.is_finite(), "{name} is {v}");
            }
        }
        assert!(s.seconds.is_finite());
    }

    #[test]
    fn dc_subnormal_and_non_finite_input_give_no_nan() {
        let dc = measure(48_000, 2, false, &vec![0.5f32; 2 * 48_000 * 5]);
        assert_finite(&dc);
        let sub = measure(48_000, 2, false, &vec![1.0e-40f32; 2 * 48_000 * 5]);
        assert_finite(&sub);
        assert_eq!(sub.integrated, None);
        let mut mixed = tone(48_000, 2, &[(-23.0, 4.0)]);
        mixed[1000] = f32::NAN;
        mixed[1001] = f32::INFINITY;
        mixed[5000] = f32::NEG_INFINITY;
        let s = measure(48_000, 2, false, &mixed);
        assert_finite(&s);
        close(s.integrated, -23.0, 0.1, "integrated with three bad samples");
    }

    #[test]
    fn a_mono_signal_is_measured_as_dual_mono() {
        for rate in RATES {
            let samples = tone(rate, 1, &[(-23.0, 20.0)]);
            close(measure(rate, 1, false, &samples).integrated, -26.0, 0.1, &format!("{rate} Hz single channel"));
            close(measure(rate, 1, true, &samples).integrated, -23.0, 0.1, &format!("{rate} Hz dual mono"));
            // Two identical channels read like dual mono.
            close(measure(rate, 2, false, &tone(rate, 2, &[(-23.0, 20.0)])).integrated, -23.0, 0.1, &format!("{rate} Hz stereo"));
        }
        // The flag does nothing to two channels.
        let st = tone(48_000, 2, &[(-23.0, 5.0)]);
        assert_eq!(measure(48_000, 2, true, &st), measure(48_000, 2, false, &st));
    }

    #[test]
    fn unsupported_formats_are_refused() {
        assert_eq!(LoudnessMeter::new(48_000, 0, false).unwrap_err(), LoudnessError::Channels(0));
        assert_eq!(LoudnessMeter::new(48_000, 3, false).unwrap_err(), LoudnessError::Channels(3));
        assert_eq!(LoudnessMeter::new(4_000, 2, false).unwrap_err(), LoudnessError::SampleRate(4_000));
        assert_eq!(TruePeak::new(48_000, 0).unwrap_err(), LoudnessError::Channels(0));
        assert!(TruePeakLimiter::new(48_000, 9, -1.0, 5.0, 50.0).is_err());
        assert!(TruePeakLimiter::new(48_000, 2, f64::NAN, 5.0, 50.0).is_err());
        assert!(TruePeakLimiter::new(48_000, 2, -1.0, 0.0, 50.0).is_err());
        assert!(TruePeakLimiter::new(48_000, 2, -1.0, 5.0, 0.0).is_err());
        assert!(!LoudnessError::Parameter("x").to_string().is_empty());
    }

    #[test]
    fn odd_sample_rates_keep_the_100_ms_grid() {
        // 11 025 Hz: a chunk is 1102.5 samples, so chunks alternate 1102 and 1103 frames.
        assert_eq!(chunk_end(11_025, 1), 1103);
        assert_eq!(chunk_end(11_025, 2), 2205);
        assert_eq!(chunk_end(11_025, 10), 11_025);
        for rate in [8_000u32, 11_025, 22_050, 32_000, 88_200, 96_000, 192_000] {
            let s = measure(rate, 2, false, &tone(rate, 2, &[(-23.0, 10.0)]));
            close(s.integrated, -23.0, 0.3, &format!("{rate} Hz integrated"));
            assert!((s.seconds - 10.0).abs() < 1e-9);
        }
    }

    #[test]
    fn snapshot_serialises_undefined_values_as_null() {
        let json = serde_json::to_string(&Snapshot::default()).unwrap();
        assert!(json.contains("\"integrated\":null") && json.contains("\"shortTerm\":null") && json.contains("\"maxMomentary\":null"), "{json}");
        let back: Snapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(back, Snapshot::default());
    }

    // ---- loudness range --------------------------------------------------------------------

    #[test]
    fn tech3342_lra_cases_1_to_4() {
        let rate = 48_000;
        let cases: [(&[(f64, f64)], f64); 4] = [
            (&[(-20.0, 20.0), (-30.0, 20.0)], 10.0),
            (&[(-20.0, 20.0), (-15.0, 20.0)], 5.0),
            (&[(-40.0, 20.0), (-20.0, 20.0)], 20.0),
            (&[(-50.0, 20.0), (-35.0, 20.0), (-20.0, 20.0), (-35.0, 20.0), (-50.0, 20.0)], 15.0),
        ];
        for (i, (segments, want)) in cases.iter().enumerate() {
            let s = measure(rate, 2, false, &tone(rate, 2, segments));
            close(s.lra, *want, 1.0, &format!("LRA case {}", i + 1));
        }
    }

    #[test]
    fn a_steady_tone_has_no_range() {
        let s = measure(48_000, 2, false, &tone(48_000, 2, &[(-23.0, 20.0)]));
        close(s.lra, 0.0, 0.05, "LRA of a steady tone");
    }

    #[test]
    fn nearest_rank_percentiles() {
        let v: Vec<f64> = (1..=100).map(f64::from).collect();
        assert_eq!(nearest_rank(&v, 95), Some(95.0));
        assert_eq!(nearest_rank(&v, 10), Some(10.0));
        let w = [1.0, 2.0, 3.0];
        assert_eq!(nearest_rank(&w, 10), Some(1.0));
        assert_eq!(nearest_rank(&w, 95), Some(3.0));
        assert_eq!(nearest_rank(&[7.0, 9.0], 95), Some(9.0));
        assert_eq!(nearest_rank(&[7.0, 9.0], 10), Some(7.0));
        assert_eq!(nearest_rank(&[], 10), None);
    }

    // ---- true peak -------------------------------------------------------------------------

    /// A sine at fs/4 with a 45 degree phase: every sample is +-0.7071 (-3.01 dBFS) and the waves
    /// peak at 1.0 between the samples.
    fn fs4_sine(frames: usize) -> Vec<f32> {
        (0..frames).map(|n| (PI * n as f64 / 2.0 + PI / 4.0).sin() as f32).collect()
    }

    #[test]
    fn true_peak_of_an_fs4_sine_at_45_degrees() {
        for rate in [48_000u32, 22_050, 96_000, 192_000] {
            let mut tp = TruePeak::new(rate, 1).unwrap();
            tp.push(&fs4_sine(rate as usize / 2));
            let sample = tp.sample_peak_dbfs().unwrap();
            assert!((sample - -3.0103).abs() < 0.001, "{rate} Hz: sample peak {sample}");
            let peak = tp.max_dbtp().unwrap();
            if rate >= 192_000 {
                // No oversampling there: the true peak is the sample peak.
                assert!((peak - sample).abs() < 1e-12, "{rate} Hz: {peak}");
            } else {
                assert!((-0.4..=0.2).contains(&peak), "{rate} Hz: true peak {peak} dBTP");
            }
        }
    }

    #[test]
    fn true_peak_of_a_997hz_sine() {
        for rate in [48_000u32, 44_100] {
            let amp = 10f64.powf(-6.0 / 20.0);
            let samples: Vec<f32> = (0..rate as usize).map(|n| (amp * (2.0 * PI * 997.0 * n as f64 / rate as f64).sin()) as f32).collect();
            let mut tp = TruePeak::new(rate, 1).unwrap();
            tp.push(&samples);
            close(tp.max_dbtp(), -6.0, 0.2, &format!("{rate} Hz true peak"));
        }
    }

    #[test]
    fn true_peak_takes_the_worst_channel_and_the_oversampling_factors_follow_the_rate() {
        assert_eq!([44_100, 48_000, 95_999, 96_000, 191_999, 192_000, 384_000].map(oversampling_factor), [4, 4, 4, 2, 2, 1, 1]);
        let mut tp = TruePeak::new(48_000, 2).unwrap();
        for n in 0..4800 {
            let v = (2.0 * PI * 997.0 * n as f64 / 48_000.0).sin() as f32;
            tp.push(&[0.1 * v, 0.5 * v]);
        }
        close(tp.max_dbtp(), -6.0, 0.2, "the louder channel");
        // The meter reports it too.
        let mut stereo = Vec::new();
        for n in 0..48_000 {
            let v = (2.0 * PI * 997.0 * n as f64 / 48_000.0).sin() as f32;
            stereo.extend([0.1 * v, 0.5 * v]);
        }
        let s = measure(48_000, 2, false, &stereo);
        close(s.true_peak, -6.0, 0.2, "meter true peak");
        close(s.sample_peak, -6.0, 0.1, "meter sample peak");
    }

    // ---- block independence ----------------------------------------------------------------

    #[test]
    fn meter_is_block_independent() {
        for rate in RATES {
            let mut samples = tone(rate, 2, &[(-30.0, 2.0), (-14.0, 2.0), (-25.0, 2.0)]);
            let extra = noise(rate as usize, 0.3);
            samples.extend(extra);
            let run = |block_frames: usize| {
                let mut m = LoudnessMeter::new(rate, 2, false).unwrap();
                for block in samples.chunks(block_frames * 2) {
                    m.push(block);
                }
                m.snapshot()
            };
            let one = run(1);
            assert!(one.integrated.is_some() && one.lra.is_some() && one.true_peak.is_some(), "{one:?}");
            assert_eq!(one, run(4096), "{rate} Hz: 1 frame at a time vs 4096");
            assert_eq!(one, run(3333), "{rate} Hz: 1 frame at a time vs 3333");
        }
    }

    #[test]
    fn reset_restores_the_initial_state() {
        let rate = 44_100;
        let samples = tone(rate, 2, &[(-20.0, 5.0)]);
        let mut m = LoudnessMeter::new(rate, 2, false).unwrap();
        m.push(&samples);
        let first = m.snapshot();
        m.reset();
        assert_eq!(m.snapshot(), Snapshot::default());
        m.push(&samples);
        assert_eq!(m.snapshot(), first);
    }

    // ---- limiter ---------------------------------------------------------------------------

    /// Run a whole signal through a limiter in blocks of `block` frames; the output has
    /// `latency` extra frames in front.
    fn limit(l: &mut TruePeakLimiter, samples: &[f32], block: usize) -> Vec<f32> {
        let mut data = samples.to_vec();
        let ch = l.channels;
        for b in data.chunks_mut(block * ch) {
            l.process(b);
        }
        data.extend(l.flush());
        data
    }

    fn true_peak_of(rate: u32, channels: u16, samples: &[f32]) -> f64 {
        let mut tp = TruePeak::new(rate, channels).unwrap();
        tp.push(samples);
        tp.max_dbtp().unwrap()
    }

    #[test]
    fn limiter_holds_the_ceiling() {
        let rate = 48_000;
        let input = tone(rate, 2, &[(6.0, 2.0)]);
        assert!(input.iter().any(|v| v.abs() > 1.9));
        let mut l = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 100.0).unwrap();
        let out = limit(&mut l, &input, 1024);
        assert_eq!(out.len(), input.len() + l.latency_samples() * 2);
        let peak = true_peak_of(rate, 2, &out);
        assert!(peak <= -0.95, "true peak {peak} dBTP is over the -1 dBTP ceiling");
        assert!(peak >= -1.3, "true peak {peak} dBTP: the limiter takes off far more than it must");
    }

    #[test]
    fn limiter_catches_a_single_loud_sample() {
        let rate = 48_000;
        let mut input = vec![0.0f32; 2 * 4800];
        let at = 2000usize;
        input[2 * at] = 2.0;
        input[2 * at + 1] = -1.0;
        let mut l = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 50.0).unwrap();
        let lat = l.latency_samples();
        let out = limit(&mut l, &input, 512);
        let hit = out[2 * (at + lat)];
        let ceiling = 10f64.powf(-1.0 / 20.0);
        assert!(hit > 0.0 && (hit as f64) <= ceiling, "the loud sample came out as {hit}");
        assert!((hit as f64 - ceiling * CEILING_MARGIN).abs() < 1e-3, "the loud sample came out as {hit}");
        // Linked: the right channel got the same gain.
        assert!((out[2 * (at + lat) + 1] as f64 + hit as f64 / 2.0).abs() < 1e-6);
        assert!(true_peak_of(rate, 2, &out) <= -0.95);
    }

    #[test]
    fn limiter_is_transparent_below_the_ceiling() {
        for rate in RATES {
            // A 1 kHz sine 3 dB under the -1 dBTP ceiling.
            let input = tone(rate, 2, &[(-4.0, 1.0)]);
            let mut l = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 100.0).unwrap();
            let lat = l.latency_samples();
            let out = limit(&mut l, &input, 997);
            let delayed = &out[lat * 2..];
            assert_eq!(delayed.len(), input.len());
            assert!(delayed.iter().zip(&input).all(|(a, b)| a.to_bits() == b.to_bits()), "{rate} Hz: the signal changed");
            assert!(out[..lat * 2].iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn limiter_delays_by_latency_samples() {
        let rate = 48_000;
        let mut l = TruePeakLimiter::new(rate, 1, -1.0, 5.0, 50.0).unwrap();
        // 5 ms of lookahead (240 frames) plus the 16 frames of the 4x interpolator.
        assert_eq!(l.latency_samples(), 240 + 16);
        let mut input = vec![0.0f32; 2000];
        input[100] = 0.1;
        let out = limit(&mut l, &input, 64);
        let at = out.iter().position(|v| *v != 0.0).unwrap();
        assert_eq!(at, 100 + l.latency_samples());
        assert_eq!(out[at], 0.1);
    }

    #[test]
    fn limiter_is_block_independent() {
        let rate = 48_000;
        let input = noise(rate as usize * 3, 1.6);
        let run = |block: usize| {
            let mut l = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 80.0).unwrap();
            limit(&mut l, &input, block)
        };
        let one = run(1);
        assert!(one.iter().zip(&input).any(|(a, b)| a != b), "the signal never reached the limiter");
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&one), bits(&run(4096)), "1 frame vs 4096");
        assert_eq!(bits(&one), bits(&run(1500)), "1 frame vs 1500");
    }

    #[test]
    fn a_flushed_limiter_starts_a_new_stream() {
        let rate = 44_100;
        let input = noise(rate as usize, 1.5);
        let mut l = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 80.0).unwrap();
        let first = limit(&mut l, &input, 700);
        let second = limit(&mut l, &input, 700);
        assert_eq!(first, second);
        let mut l2 = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 80.0).unwrap();
        let mut data = input.clone();
        l2.process(&mut data);
        l2.reset();
        assert_eq!(limit(&mut l2, &input, 700), first);
    }

    #[test]
    fn limiter_process_does_not_allocate() {
        let rate = 48_000;
        let mut l = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 50.0).unwrap();
        let before = l.capacity_sum();
        let mut input = noise(rate as usize * 2, 1.8);
        for block in input.chunks_mut(2 * 777) {
            l.process(block);
        }
        assert_eq!(l.capacity_sum(), before, "a buffer was reallocated while processing");
        let tail = l.flush();
        assert_eq!(tail.len(), l.latency_samples() * 2);
        assert_eq!(l.capacity_sum(), before);
    }

    /// The setters the Limiter effect calls every sub-block.
    #[test]
    fn limiter_setters_take_effect_without_reallocating() {
        let rate = 48_000;
        let input = tone(rate, 2, &[(6.0, 1.0)]);
        // Built at -1 dBTP / 50 ms, switched to -6 dBTP / 200 ms: the same as built that way.
        let mut set = TruePeakLimiter::new(rate, 2, -1.0, 5.0, 50.0).unwrap();
        let before = set.capacity_sum();
        set.set_ceiling(-6.0);
        set.set_release(200.0);
        let mut built = TruePeakLimiter::new(rate, 2, -6.0, 5.0, 200.0).unwrap();
        let a = limit(&mut set, &input, 512);
        let b = limit(&mut built, &input, 512);
        assert_eq!(a, b);
        assert_eq!(set.capacity_sum(), before);
        let peak = true_peak_of(rate, 2, &a);
        assert!((-6.3..=-5.95).contains(&peak), "true peak {peak} dBTP");
        // Bad values leave the settings alone.
        let mut odd = TruePeakLimiter::new(rate, 2, -6.0, 5.0, 200.0).unwrap();
        odd.set_ceiling(f64::NAN);
        odd.set_ceiling(30.0);
        odd.set_release(0.0);
        odd.set_release(f64::INFINITY);
        assert_eq!(limit(&mut odd, &input, 512), b);
    }

    #[test]
    fn limiter_handles_every_oversampling_factor() {
        for rate in [22_050u32, 96_000, 192_000] {
            let input = tone(rate, 1, &[(6.0, 0.5)]);
            let mut l = TruePeakLimiter::new(rate, 1, -2.0, 3.0, 60.0).unwrap();
            let out = limit(&mut l, &input, 256);
            let peak = true_peak_of(rate, 1, &out);
            assert!(peak <= -1.95, "{rate} Hz: true peak {peak}");
        }
    }
}

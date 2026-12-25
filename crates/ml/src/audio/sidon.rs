//! Sidon (`sarulab-speech/sidon-v0.1`: speech restoration, a w2v-BERT 2.0 encoder
//! with LoRA adapters and a DAC-style vocoder to 48 kHz) around its two networks, ported from
//! Speech Studio's Python bridge (`python/bridges/enhance.py` `run_sidon`, the reference until it was
//! removed), and wired into the worker's
//! `enhance` command ([`super::enhance`]).
//!
//! The networks run as ONNX exports of the published TorchScript ([`Networks`]); everything around
//! them is here:
//!
//! - **Input**: peak to 0.95, a 50 Hz second-order high-pass (the audio EQ cookbook's, Q = 1/√2,
//!   clipped to ±1) at the input's rate, then 16 kHz by scipy's `resample_poly` (Kaiser β 5 FIR,
//!   `10 · max(up, down)` taps each side) — [`prepare`].
//! - **Features** (w2v-BERT 2.0's `SeamlessM4TFeatureExtractor`): 25 ms povey-windowed frames
//!   every 10 ms of the samples at 16-bit scale, DC removed, pre-emphasis 0.97, 80 Kaldi log mel
//!   banks (512-point FFT), each band normalised over the chunk, frames padded with 1.0 to an even
//!   count and stacked in pairs → `[T, 160]` at 50 Hz — [`features`].
//! - **Chunks**: 96 s at 16 kHz (a tail under 1 s rides with the chunk before it), each padded by
//!   160 zeros each side; the encoder's last frame is carried in front of the next chunk's and its
//!   samples are decoded there, so a chunk drops the decoder's last frame before it. The bridge's
//!   framing ([`Framing::Bridge`]) drops 960 samples (the voice 7 ms late, 986 short, 26 more per
//!   join); 2730 ([`Framing::Aligned`], the default) drops 934, keeps the last chunk's last frame
//!   and takes [`DELAY`] samples off the front, so the result is in step with the input.
//!
//! The arithmetic is `f64` (the bridge's numpy is too); the networks' input is `f32`.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;

use super::clearvoice::{kaldi_mel_banks, lfilter};
use crate::engine::JobError;

/// The networks' input rate and the output rate.
pub const IN_RATE: u32 = 16_000;
pub const OUT_RATE: u32 = 48_000;
/// Samples (16 kHz) per pass: the model's published demo uses 96 s.
pub const CHUNK: usize = 16_000 * 96;
/// The retry levels of a pass: 96 s, then 48 s chunks (a card whose room is too
/// small for 96 s starts there, [`crate::audio::enhance::budget_level`]). No 24 s level: on the
/// 2080 Ti it peaked higher than 48 s (3.48 vs 3.16 GB over idle, 100 s of speech, GPU turn).
pub const LEVELS: u8 = 1;

/// The chunk (16 kHz samples) of retry `level`: 96 s halved per level.
pub fn chunk_at(level: u8) -> usize {
    CHUNK >> level.min(LEVELS)
}
/// A tail shorter than this rides with the chunk before it.
const MIN_TAIL: usize = 16_000;
/// Zeros on each side of a chunk before the features.
pub const PAD: usize = 160;
/// Encoder input width (two stacked 80-band frames), hidden width, decoder samples per frame.
pub const FEATS: usize = 160;
pub const HIDDEN: usize = 1024;
pub const UPSAMPLE: usize = 960;
/// Samples the decoder answers short of `UPSAMPLE · frames` (measured; the bridge keeps the
/// shortfall: the output is 26 + 960 samples short of the input, 26 more per later chunk).
pub const DECODER_TRIM: usize = 26;
/// Samples (48 kHz) the voice sits behind the input in the bridge's framing: the
/// 160 zeros in front (10 ms) less what the models' own alignment gives back. Measured on the
/// loudness envelope of the earlier fixtures (`live_alignment`).
pub const DELAY: usize = 336;
const FRAME: usize = 400;
const SHIFT: usize = 160;
const FFT: usize = 512;
const MELS: usize = 80;
const WAV_SCALE: f64 = 32768.0;
/// float32's epsilon: the log mel's floor.
const MEL_FLOOR: f64 = 1.192_092_955_078_125e-7;
const HIGHPASS_HZ: f64 = 50.0;
const PEAK: f64 = 0.95;

/// The two networks (ONNX sessions in the worker; stand-ins in tests).
pub trait Networks {
    /// Encoder: `feats` (`frames × FEATS`, frame-major) → hidden states (`frames × HIDDEN`).
    fn encode(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError>;
    /// Decoder: hidden states (`HIDDEN × frames`, channel-major) → up to `UPSAMPLE · frames` samples
    /// (Sidon's answers [`DECODER_TRIM`] fewer: its transposed convolutions' trim).
    fn decode(&self, hidden: &[f32], frames: usize) -> Result<Vec<f32>, JobError>;
}

/// The bridge's `highpass_biquad`: a second-order high-pass at `cutoff` Hz (Q = 1/√2), zero
/// initial state, clipped to ±1.
pub fn highpass(x: &[f64], rate: f64, cutoff: f64) -> Vec<f64> {
    let w0 = std::f64::consts::TAU * cutoff / rate;
    let alpha = w0.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
    let cos = w0.cos();
    let a0 = 1.0 + alpha;
    let b = [(1.0 + cos) / 2.0 / a0, -(1.0 + cos) / a0, (1.0 + cos) / 2.0 / a0];
    let a = [1.0, -2.0 * cos / a0, (1.0 - alpha) / a0];
    lfilter(&b, &a, x, vec![0.0; 2]).into_iter().map(|v| v.clamp(-1.0, 1.0)).collect()
}

/// The zeroth-order modified Bessel function of the first kind (power series; exact to f64 for
/// the Kaiser window's arguments ≤ 5).
fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    sum
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

/// scipy's `firwin(taps, cutoff, window=('kaiser', beta))`: a low-pass at `cutoff` (relative to
/// Nyquist), symmetric Kaiser window, scaled to unit gain at DC.
pub fn firwin_kaiser(taps: usize, cutoff: f64, beta: f64) -> Vec<f64> {
    let alpha = 0.5 * (taps as f64 - 1.0);
    let i0b = bessel_i0(beta);
    let mut h: Vec<f64> = (0..taps)
        .map(|n| {
            let m = n as f64 - alpha;
            let r = if alpha > 0.0 { m / alpha } else { 0.0 };
            cutoff * sinc(cutoff * m) * bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b
        })
        .collect();
    let s: f64 = h.iter().sum();
    if s != 0.0 {
        h.iter_mut().for_each(|v| *v /= s);
    }
    h
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// scipy's `resample_poly(x, up, down)` (Kaiser β 5, zero padding; `up` / `down` reduced first).
pub fn resample_poly(x: &[f64], up: usize, down: usize) -> Vec<f64> {
    let g = gcd(up, down).max(1);
    let (up, down) = (up / g, down / g);
    if up == down {
        return x.to_vec();
    }
    let n_in = x.len();
    let n_out = (n_in * up).div_ceil(down);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let h: Vec<f64> = firwin_kaiser(2 * half_len + 1, 1.0 / max_rate as f64, 5.0).into_iter().map(|v| v * up as f64).collect();
    // The output sample `m` sits at `(m + pre_remove) · down` of the upsampled, filtered signal,
    // whose filter starts `pre_pad` zeros late (scipy's alignment).
    let pre_pad = down - half_len % down;
    let pre_remove = (half_len + pre_pad) / down;
    (0..n_out)
        .map(|m| {
            let t = (m + pre_remove) * down;
            let Some(t) = t.checked_sub(pre_pad) else { return 0.0 };
            // Taps `i` with `t − i` a multiple of `up` inside the input: `i = t mod up + k · up`.
            let mut acc = 0.0;
            let mut i = t % up;
            while i < h.len() && i <= t {
                let j = (t - i) / up;
                if j < n_in {
                    acc += h.get(i).copied().unwrap_or(0.0) * x.get(j).copied().unwrap_or(0.0);
                }
                i += up;
            }
            acc
        })
        .collect()
}

/// The bridge's `resample(x, rate, 16000)` (`f32` out, as it hands it on).
pub fn to_16k(x: &[f64], rate: u32) -> Vec<f32> {
    let r = rate as usize;
    let t = IN_RATE as usize;
    if r == t {
        return x.iter().map(|v| *v as f32).collect();
    }
    resample_poly(x, t, r).into_iter().map(|v| v as f32).collect()
}

/// The input stage at `rate`: peak to 0.95, the 50 Hz high-pass, 16 kHz.
pub fn prepare(x: &[f32], rate: u32) -> Vec<f32> {
    let mut x: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if peak > 0.0 {
        x.iter_mut().for_each(|v| *v = *v / peak * PEAK);
    }
    to_16k(&highpass(&x, f64::from(rate), HIGHPASS_HZ), rate)
}

/// w2v-BERT 2.0's features of the (already padded) 16 kHz samples `x16`: `(frames, frames × FEATS)`
/// (frame-major; two stacked 80-band frames per row).
pub fn features(x16: &[f32]) -> (usize, Vec<f32>) {
    let n = x16.len();
    let frames = if n >= FRAME { 1 + (n - FRAME) / SHIFT } else { 0 };
    let window: Vec<f64> = (0..FRAME).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / (FRAME - 1) as f64).cos()).powf(0.85)).collect();
    let banks = kaldi_mel_banks(MELS, FFT, f64::from(IN_RATE));
    let bins = FFT / 2 + 1;
    let fft = FftPlanner::<f64>::new().plan_fft_forward(FFT);
    let mut buf = vec![Complex64::new(0.0, 0.0); FFT];
    let mut frame = vec![0.0f64; FRAME];
    let mut power = vec![0.0f64; bins];
    let mut mel = vec![0.0f64; frames * MELS];
    for (t, row) in mel.as_chunks_mut::<MELS>().0.iter_mut().enumerate() {
        let start = t * SHIFT;
        for (k, f) in frame.iter_mut().enumerate() {
            *f = f64::from(x16.get(start + k).copied().unwrap_or(0.0)) * WAV_SCALE;
        }
        let mean = frame.iter().sum::<f64>() / FRAME as f64;
        frame.iter_mut().for_each(|v| *v -= mean);
        // Pre-emphasis from the end so each sample sees its unemphasised neighbour.
        for k in (1..FRAME).rev() {
            let prev = frame.get(k - 1).copied().unwrap_or(0.0);
            if let Some(v) = frame.get_mut(k) {
                *v -= 0.97 * prev;
            }
        }
        if let Some(v) = frame.first_mut() {
            *v *= 1.0 - 0.97;
        }
        for (k, c) in buf.iter_mut().enumerate() {
            let v = frame.get(k).zip(window.get(k)).map(|(a, w)| a * w).unwrap_or(0.0);
            *c = Complex64::new(v, 0.0);
        }
        fft.process(&mut buf);
        for (p, c) in power.iter_mut().zip(&buf) {
            *p = c.norm_sqr();
        }
        for (m, out) in row.iter_mut().enumerate() {
            let e: f64 = banks.get(m * bins..(m + 1) * bins).unwrap_or_default().iter().zip(&power).map(|(w, p)| w * p).sum();
            *out = e.max(MEL_FLOOR).ln();
        }
    }
    if frames > 1 {
        for m in 0..MELS {
            let col = || mel.iter().skip(m).step_by(MELS);
            let mean = col().sum::<f64>() / frames as f64;
            let var = col().map(|v| (v - mean).powi(2)).sum::<f64>() / (frames - 1) as f64;
            let scale = 1.0 / (var + 1e-7).sqrt();
            mel.iter_mut().skip(m).step_by(MELS).for_each(|v| *v = (*v - mean) * scale);
        }
    }
    if frames % 2 == 1 {
        mel.extend(std::iter::repeat_n(1.0, MELS));
    }
    let rows = mel.len() / FEATS;
    (rows, mel.into_iter().map(|v| v as f32).collect())
}

/// The bridge's chunk bounds over `n` samples at 16 kHz.
pub fn chunks(n: usize) -> Vec<(usize, usize)> {
    chunks_of(n, CHUNK)
}

/// [`chunks`] at `chunk` samples a pass (a shorter chunk on a small card).
pub fn chunks_of(n: usize, chunk: usize) -> Vec<(usize, usize)> {
    let mut starts: Vec<usize> = (0..n).step_by(chunk.max(MIN_TAIL)).collect();
    if starts.len() > 1 && starts.last().is_some_and(|s| n - s < MIN_TAIL) {
        starts.pop();
    }
    starts.iter().enumerate().map(|(i, s)| (*s, starts.get(i + 1).copied().unwrap_or(n))).collect()
}

/// How the chunks' outputs are joined and where the voice sits in time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Framing {
    /// The Python bridge's, kept for the parity tests: the voice [`DELAY`] samples late, 986
    /// samples short of the input, 26 more per later chunk (each join skips [`DECODER_TRIM`]
    /// samples).
    Bridge,
    /// In step with the input: each join keeps every sample of the carried frame
    /// (only `UPSAMPLE − DECODER_TRIM` samples are dropped before it), the last chunk keeps its
    /// last frame, the front's [`DELAY`] samples are taken off, and the result is padded (zeros,
    /// a few milliseconds at most) to exactly the input's length.
    Aligned,
}

/// Sidon on mono `x` at `rate` → 48 kHz mono, `⌊48000 / rate · len⌋` samples, in step with the
/// input ([`Framing::Aligned`]). `progress(fraction)` before each chunk; an error from it stops.
pub fn enhance(x: &[f32], rate: u32, nets: &dyn Networks, progress: &mut dyn FnMut(f64) -> Result<(), JobError>) -> Result<Vec<f32>, JobError> {
    enhance_framed(x, rate, nets, Framing::Aligned, progress)
}

/// [`enhance`] with the chunks joined as `framing` says.
pub fn enhance_framed(
    x: &[f32],
    rate: u32,
    nets: &dyn Networks,
    framing: Framing,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    enhance_chunked(x, rate, nets, framing, CHUNK, progress)
}

/// [`enhance_framed`] in passes of `chunk` samples at 16 kHz ([`chunk_at`]).
pub fn enhance_chunked(
    x: &[f32],
    rate: u32,
    nets: &dyn Networks,
    framing: Framing,
    chunk: usize,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    // The whole run is the part of every chunk, then the length fixed.
    let part = enhance_part(x, rate, nets, framing, chunk, None, progress)?;
    let mut out = part.samples;
    if framing == Framing::Aligned {
        out.resize(part.n_out, 0.0);
    }
    out.truncate(part.n_out);
    progress(1.0)?;
    Ok(out)
}

/// Chunks `from..to` of a Sidon run ([`enhance_part`]): their samples as the whole
/// run has them before its length is fixed, how many chunks the whole run has, and its length.
#[derive(Clone, Debug, PartialEq)]
pub struct Part {
    pub samples: Vec<f32>,
    pub chunks: usize,
    pub n_out: usize,
}

/// Encode chunk `a..b` of the 16 kHz input (padded as every chunk is).
fn encode_chunk(x16: &[f32], a: usize, b: usize, nets: &dyn Networks) -> Result<(usize, Vec<f32>), JobError> {
    let mut chunk = vec![0.0f32; PAD];
    chunk.extend_from_slice(x16.get(a..b).unwrap_or_default());
    chunk.extend(std::iter::repeat_n(0.0, PAD));
    let (frames, feats) = features(&chunk);
    if frames == 0 {
        return Err(JobError::bad_request(format!("{} samples are too short for Sidon", b.saturating_sub(a))));
    }
    let h = nets.encode(&feats, frames)?;
    if h.len() != frames * HIDDEN {
        return Err(JobError::internal(format!("Sidon's encoder answered {} values for {frames} frames", h.len())));
    }
    Ok((frames, h))
}

/// The chunks `range` of the whole input's grid (`None`: all) as the whole run makes
/// them (one long job split across two cards, `aibridge::split`): a part after the first encodes
/// the chunk before it for the decoder's carried frame (exact: a chunk's encoding depends on that
/// chunk alone); the front [`DELAY`] comes off only in the first part. Joining the parts in order
/// and fixing the length to `n_out` ([`enhance_chunked`]) gives the whole run bit for bit.
/// `progress(fraction)` before each of its chunks.
pub fn enhance_part(
    x: &[f32],
    rate: u32,
    nets: &dyn Networks,
    framing: Framing,
    chunk: usize,
    range: Option<std::ops::Range<usize>>,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Part, JobError> {
    if rate == 0 {
        return Err(JobError::bad_request("the sample rate is 0"));
    }
    let n_out = (f64::from(OUT_RATE) / f64::from(rate) * x.len() as f64) as usize;
    let x16 = prepare(x, rate);
    let bounds = chunks_of(x16.len(), chunk);
    // A share's `to` past the last chunk means to the end (the host plans from the duration).
    let r = range.map_or(0..bounds.len(), |r| r.start..r.end.min(bounds.len()));
    if r.start >= r.end || r.end > bounds.len() {
        return Err(JobError::bad_request(format!("chunks {}..{} of a run of {}", r.start, r.end, bounds.len())));
    }
    if framing == Framing::Bridge && r != (0..bounds.len()) {
        return Err(JobError::bad_request("the bridge's framing runs whole"));
    }
    let mut out: Vec<f32> = Vec::with_capacity(n_out + UPSAMPLE);
    let mut carry: Option<Vec<f32>> = None;
    if let Some(&(a, b)) = r.start.checked_sub(1).and_then(|p| bounds.get(p)) {
        let (frames, h) = encode_chunk(&x16, a, b, nets)?;
        carry = h.get(frames.saturating_sub(1) * HIDDEN..).map(<[f32]>::to_vec);
    }
    let n = r.len();
    for (i, (a, b)) in bounds.iter().enumerate().skip(r.start).take(n) {
        progress((i - r.start) as f64 / n as f64)?;
        let last = i + 1 == bounds.len();
        let (_, h) = encode_chunk(&x16, *a, *b, nets)?;
        let mut hidden = carry.take().unwrap_or_default();
        hidden.extend_from_slice(&h);
        let t = hidden.len() / HIDDEN;
        carry = hidden.get(t.saturating_sub(1) * HIDDEN..).map(<[f32]>::to_vec);
        // `[t, HIDDEN]` → `[HIDDEN, t]` for the decoder's convolutions.
        let mut tr = vec![0.0f32; hidden.len()];
        for (f, row) in hidden.as_chunks::<HIDDEN>().0.iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                if let Some(o) = tr.get_mut(c * t + f) {
                    *o = *v;
                }
            }
        }
        let y = nets.decode(&tr, t)?;
        if y.len() > t * UPSAMPLE {
            return Err(JobError::internal(format!("Sidon's decoder answered {} samples for {t} frames", y.len())));
        }
        // The last frame is decoded again at the start of the next chunk (where it has its
        // successors), so it is dropped here: the whole frame in the bridge's framing, its
        // `UPSAMPLE − DECODER_TRIM` samples in ours (the decoder's shortfall is at its end).
        let cut = match framing {
            Framing::Bridge => UPSAMPLE,
            Framing::Aligned if last => 0,
            Framing::Aligned => UPSAMPLE - DECODER_TRIM,
        };
        out.extend_from_slice(y.get(..y.len().saturating_sub(cut)).unwrap_or_default());
    }
    if framing == Framing::Aligned && r.start == 0 {
        out.drain(..DELAY.min(out.len()));
    }
    Ok(Part { samples: out, chunks: bounds.len(), n_out })
}

#[cfg(test)]
#[path = "sidon_tests.rs"]
mod tests;

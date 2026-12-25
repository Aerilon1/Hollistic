//! The hybrid transformer separation model's signal path in Rust
//! Voice Isolation's Best mode.
//!
//! HTDemucs (A. Défossez, Meta, 2022; code MIT) has two branches: a waveform branch and a
//! spectrogram branch whose outputs are summed per stem. The ONNX export holds the network
//! **without** its STFT and inverse STFT (neither exports cleanly), so this file is that front
//! and back end, matching the reference's `_spec` / `_ispec` / `spectro` / `ispectro`:
//!
//! - **STFT**: 4096-point periodic Hann window, hop 1024, `normalized` (× 1/64). The segment of
//!   `L` samples is first reflection-padded by 1536 left and `1536 + ⌈L/1024⌉·1024 − L` right,
//!   then (the transform's `center`) by 2048 more on each side by reflection; of the `⌈L/1024⌉ + 4`
//!   frames, the first two and last two are dropped, and of the 2049 bins the last (Nyquist).
//! - **Complex as channels** (the model's `cac`): channel `2c` is the real part of audio channel
//!   `c`, `2c + 1` its imaginary part: `[1, 2C, 2048, T]` in, `[1, S, 2C, 2048, T]` out.
//! - **Inverse**: the dropped bin and frames come back as zeros; inverse FFT × 64, windowed,
//!   overlap-added and divided by the window's squared sum (the transform's least-squares
//!   inverse); the 2048 + 1536 samples of padding are cut. Analysis then synthesis gives the
//!   input back away from the segment's first and last 1536 samples, whose dropped frames the
//!   network learnt around (the transition weights fade them out).
//! - **The branch sum**: stem = time branch + inverse STFT of the spectral branch.
//! - **Normalisation**: the reference separates `(x − mean) / std` of the input's channel mean and
//!   scales each stem back (`· std + mean`) over the whole request.
//!
//! The network runs on 7.8 s segments (343 980 samples, its training length) with 25 %
//! overlap ([`super::chunks`]). The stems are drums, bass, other, vocals; the fine-tuned vocals
//! checkpoint's "vocals" is the voice. An export may keep only that stem (`S` = 1).

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use super::chunks::{self, Grid};
use crate::engine::JobError;

/// The model's rate.
pub const SR: u32 = 44_100;
/// FFT size.
pub const NFFT: usize = 4096;
/// Hop.
pub const HOP: usize = NFFT / 4;
/// Bins the network sees (the Nyquist bin is dropped).
pub const BINS: usize = NFFT / 2;
/// Audio channels the network reads.
pub const CHANNELS: usize = 2;
/// Samples per segment (7.8 s, the training length).
pub const SEGMENT: usize = 343_980;
/// Segment overlap.
pub const OVERLAP: f64 = 0.25;
/// The stems of a four-stem export, in order.
pub const SOURCES: [&str; 4] = ["drums", "bass", "other", "vocals"];
/// The voice stem of a four-stem export.
pub const VOCALS: usize = 3;
/// The registry id of the export.
pub const MODEL_ID: &str = "htdemucs-vocals";
/// Where the export lives under the models folder.
pub const MODEL_FILE: &str = "audio/htdemucs/htdemucs_vocals.onnx";
/// The export's input and output names.
pub const INPUT_MIX: &str = "mix";
pub const INPUT_SPEC: &str = "z";
pub const OUTPUT_TIME: &str = "time";
pub const OUTPUT_SPEC: &str = "spec";

/// The padding `_spec` adds on each side before the transform.
const PAD: usize = HOP / 2 * 3;
/// `normalized`: forward × 1/√NFFT, inverse × √NFFT.
const NORM: f32 = 64.0;

/// Frames of a segment of `len` samples.
pub fn frames(len: usize) -> usize {
    len.div_ceil(HOP)
}

/// The periodic Hann window of [`NFFT`] samples.
pub fn window() -> Vec<f32> {
    (0..NFFT).map(|i| (0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / NFFT as f64).cos()) as f32).collect()
}

/// `x` padded by reflection (not repeating the edge sample), as the reference's `pad1d`: an input
/// no longer than the larger pad is first extended with zeros on the right (then the left).
pub fn reflect_pad(x: &[f32], left: usize, right: usize) -> Vec<f32> {
    let mut base = x.to_vec();
    let (mut left, mut right) = (left, right);
    let max = left.max(right);
    if base.len() <= max {
        let extra = max - base.len() + 1;
        let extra_right = right.min(extra);
        let extra_left = extra - extra_right;
        let mut padded = vec![0.0; extra_left];
        padded.extend_from_slice(&base);
        padded.resize(padded.len() + extra_right, 0.0);
        base = padded;
        left -= extra_left;
        right -= extra_right;
    }
    let n = base.len();
    let at = |i: i64| base.get(chunks::mirror(i, n)).copied().unwrap_or(0.0);
    let mut out = Vec::with_capacity(n + left + right);
    out.extend((0..left).map(|i| at(left as i64 - i as i64)));
    out.extend_from_slice(&base);
    out.extend((0..right).map(|j| at(n as i64 + j as i64)));
    out
}

/// One channel's spectrogram: [`BINS`] × `frames`, bin-major (`data[bin · frames + t]`).
#[derive(Clone, Debug, PartialEq)]
pub struct Spec {
    pub frames: usize,
    pub data: Vec<Complex32>,
}

/// The STFT the network reads (see the module docs) of `x`.
pub fn stft(x: &[f32]) -> Spec {
    let le = frames(x.len());
    let xp = reflect_pad(x, PAD, PAD + le * HOP - x.len());
    let xc = reflect_pad(&xp, NFFT / 2, NFFT / 2);
    let w = window();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(NFFT);
    let mut data = vec![Complex32::new(0.0, 0.0); BINS * le];
    let mut buf = vec![Complex32::new(0.0, 0.0); NFFT];
    for t in 0..le {
        // Frame t + 2 of the transform (the first two are dropped).
        let start = (t + 2) * HOP;
        for (i, b) in buf.iter_mut().enumerate() {
            *b = Complex32::new(xc.get(start + i).copied().unwrap_or(0.0) * w.get(i).copied().unwrap_or(0.0), 0.0);
        }
        fft.process(&mut buf);
        for (k, v) in buf.iter().take(BINS).enumerate() {
            if let Some(d) = data.get_mut(k * le + t) {
                *d = v / NORM;
            }
        }
    }
    Spec { frames: le, data }
}

/// The inverse of [`stft`] (see the module docs): `length` samples.
pub fn istft(z: &Spec, length: usize) -> Vec<f32> {
    let le = z.frames;
    // The transform's frames: two zero frames each side.
    let total = le + 4;
    let w = window();
    let ifft = FftPlanner::<f32>::new().plan_fft_inverse(NFFT);
    let ola_len = NFFT + HOP * (total - 1);
    let mut ola = vec![0f32; ola_len];
    let mut env = vec![0f32; ola_len];
    for f in 0..total {
        for (i, wv) in w.iter().enumerate() {
            if let Some(e) = env.get_mut(f * HOP + i) {
                *e += wv * wv;
            }
        }
    }
    let mut buf = vec![Complex32::new(0.0, 0.0); NFFT];
    for t in 0..le {
        buf.iter_mut().for_each(|b| *b = Complex32::new(0.0, 0.0));
        for k in 0..BINS {
            let v = z.data.get(k * le + t).copied().unwrap_or_default();
            if let Some(b) = buf.get_mut(k) {
                *b = v;
            }
            if k > 0
                && let Some(b) = buf.get_mut(NFFT - k)
            {
                *b = v.conj();
            }
        }
        // A real signal's DC bin is real (the c2r transform ignores its imaginary part).
        if let Some(b) = buf.first_mut() {
            b.im = 0.0;
        }
        ifft.process(&mut buf);
        let start = (t + 2) * HOP;
        for (i, (b, wv)) in buf.iter().zip(&w).enumerate() {
            if let Some(o) = ola.get_mut(start + i) {
                *o += b.re / NFFT as f32 * NORM * wv;
            }
        }
    }
    // Cut the transform's centre padding, then `_spec`'s.
    let skip = NFFT / 2 + PAD;
    (0..length)
        .map(|i| {
            let j = skip + i;
            match (ola.get(j), env.get(j)) {
                (Some(o), Some(e)) if *e > 1e-11 => o / e,
                _ => 0.0,
            }
        })
        .collect()
}

/// Spectrograms of `C` channels as the network's complex-as-channels input `[1, 2C, BINS, T]`.
pub fn to_cac(specs: &[Spec]) -> Vec<f32> {
    let t = specs.first().map_or(0, |s| s.frames);
    let mut out = vec![0f32; specs.len() * 2 * BINS * t];
    for (c, s) in specs.iter().enumerate() {
        for (i, v) in s.data.iter().enumerate().take(BINS * t) {
            if let Some(o) = out.get_mut((2 * c) * BINS * t + i) {
                *o = v.re;
            }
            if let Some(o) = out.get_mut((2 * c + 1) * BINS * t + i) {
                *o = v.im;
            }
        }
    }
    out
}

/// Stem `stem`'s `channels` spectrograms from the network's `[1, S, 2C, BINS, T]` output.
pub fn from_cac(data: &[f32], stem: usize, channels: usize, frames: usize) -> Vec<Spec> {
    let plane = BINS * frames;
    let base = stem * 2 * channels * plane;
    (0..channels)
        .map(|c| {
            let re = data.get(base + 2 * c * plane..base + (2 * c + 1) * plane).unwrap_or_default();
            let im = data.get(base + (2 * c + 1) * plane..base + (2 * c + 2) * plane).unwrap_or_default();
            let mut d: Vec<Complex32> = re.iter().zip(im).map(|(r, i)| Complex32::new(*r, *i)).collect();
            d.resize(plane, Complex32::new(0.0, 0.0));
            Spec { frames, data: d }
        })
        .collect()
}

/// The network's two outputs for one segment.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Branches {
    /// Stems in the output (4, or 1 for a vocals-only export).
    pub stems: usize,
    /// The waveform branch `[1, S, C, L]`.
    pub time: Vec<f32>,
    /// The spectral branch `[1, S, 2C, BINS, T]` (complex as channels).
    pub spec: Vec<f32>,
}

/// The network: `mix` `[1, C, L]` and its spectrogram `z` `[1, 2C, BINS, T]` → [`Branches`].
pub trait Network {
    fn run(&self, mix: &[f32], z: &[f32], channels: usize, length: usize, frames: usize) -> Result<Branches, JobError>;
}

/// The voice stem of one segment (planar channels of one length) through `net`.
pub fn segment_voice(seg: &[Vec<f32>], net: &dyn Network) -> Result<Vec<Vec<f32>>, JobError> {
    let c = seg.len();
    let l = seg.first().map_or(0, Vec::len);
    let specs: Vec<Spec> = seg.iter().map(|x| stft(x)).collect();
    let t = frames(l);
    let z = to_cac(&specs);
    let mix: Vec<f32> = seg.iter().flatten().copied().collect();
    let out = net.run(&mix, &z, c, l, t)?;
    let s = out.stems.max(1);
    if out.time.len() != s * c * l || out.spec.len() != s * 2 * c * BINS * t {
        return Err(JobError::internal(format!(
            "{MODEL_ID}: outputs of {} and {} values for {s} stem(s) of {c} channel(s), {l} samples",
            out.time.len(),
            out.spec.len()
        )));
    }
    let stem = if s == 1 { 0 } else { VOCALS.min(s - 1) };
    let spec = from_cac(&out.spec, stem, c, t);
    Ok((0..c)
        .map(|ch| {
            let x = istft(spec.get(ch).unwrap_or(&Spec { frames: t, data: vec![] }), l);
            let base = (stem * c + ch) * l;
            let time = out.time.get(base..base + l).unwrap_or_default();
            x.iter().zip(time).map(|(a, b)| a + b).collect()
        })
        .collect())
}

/// The reference's normalisation of a request (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Norm {
    pub mean: f32,
    pub std: f32,
}

impl Norm {
    /// Mean and (unbiased) standard deviation + 1e-8 of the channels' mean.
    pub fn of(channels: &[Vec<f32>]) -> Norm {
        let n = channels.iter().map(Vec::len).min().unwrap_or(0);
        let c = channels.len().max(1) as f64;
        let mono: Vec<f64> = (0..n).map(|i| channels.iter().map(|x| f64::from(x.get(i).copied().unwrap_or(0.0))).sum::<f64>() / c).collect();
        let mean = if n > 0 { mono.iter().sum::<f64>() / n as f64 } else { 0.0 };
        let var = if n > 1 { mono.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (n - 1) as f64 } else { 0.0 };
        Norm { mean: mean as f32, std: (var.sqrt() + 1e-8) as f32 }
    }
}

/// The voice of planar `channels` at [`SR`] (all one length) through `net`, segment by segment;
/// `progress(done, total)` after each segment (its error stops the run).
pub fn voice(channels: &[Vec<f32>], net: &dyn Network, progress: &mut dyn FnMut(usize, usize) -> Result<(), JobError>) -> Result<Vec<Vec<f32>>, JobError> {
    let norm = Norm::of(channels);
    let x: Vec<Vec<f32>> = channels.iter().map(|c| c.iter().map(|v| (v - norm.mean) / norm.std).collect()).collect();
    let y = chunks::run(&x, Grid::new(SEGMENT, OVERLAP), &mut |seg| segment_voice(seg, net), progress)?;
    Ok(y.into_iter().map(|c| c.into_iter().map(|v| v * norm.std + norm.mean).collect()).collect())
}

#[cfg(test)]
#[path = "demucs_tests.rs"]
mod tests;

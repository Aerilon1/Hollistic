//! DeepFilterNet3's signal path in Rust:
//! the speech enhancer behind Voice Isolation's Fast mode.
//!
//! DeepFilterNet3 (H. Schröter et al., 2023; code and weights MIT OR Apache-2.0) is three small
//! networks around a classic STFT front end. This file is that front end and back end, ported from
//! the reference implementation's Rust library and its Python model code:
//!
//! - **STFT** at 48 kHz: 960-sample frames every 480 samples (50 % overlap), the Vorbis window
//!   (`sin(π/2 · sin²(π(n + ½)/480))`, which overlaps-adds to one), spectra scaled by `1/960`;
//!   the inverse is the unscaled inverse FFT, windowed again and overlap-added. Analysis then
//!   synthesis gives back the input delayed by one hop.
//! - **Features** per frame: 32 ERB band energies in dB (`10 log10(mean |X|² + 1e-10)`), minus
//!   their running mean (`α = 0.99`, from −60 … −90 dB), over 40; and the first 96 bins divided
//!   by the square root of their running magnitude (`α = 0.99`, from 0.001 … 0.0001).
//! - **The networks** (`enc`, `erb_dec`, `df_dec`; [`Nets`]) read the features two frames ahead
//!   (the model's lookahead) and give 32 ERB gains and, for the first 96 bins, an order-5 complex
//!   filter per frame.
//! - **Enhancement**: every bin is scaled by its ERB band's gain; the first 96 bins are instead
//!   the deep filter of the noisy spectrum, `Σₙ X[t − 2 + n] · C[t, n]` over the five frames
//!   around `t`; an optional attenuation limit mixes the noisy spectrum back.
//!
//! The whole input runs through the networks in one pass (a background render): their
//! recurrent state carries across the input, no block restarts.

use rustfft::FftPlanner;
use rustfft::num_complex::Complex32;

use crate::engine::JobError;

/// The model's rate.
pub const SR: u32 = 48_000;
/// Frame length (samples).
pub const FFT: usize = 960;
/// Hop (samples).
pub const HOP: usize = 480;
/// Spectrum bins per frame.
pub const BINS: usize = FFT / 2 + 1;
/// ERB bands.
pub const NB_ERB: usize = 32;
/// Bins the deep filter covers.
pub const NB_DF: usize = 96;
/// Deep filter taps (frames).
pub const DF_ORDER: usize = 5;
/// Frames of the future the deep filter reads.
pub const DF_LOOKAHEAD: usize = 2;
/// Frames ahead the networks read their features.
pub const CONV_LOOKAHEAD: usize = 2;
/// The fewest bins an ERB band has.
pub const MIN_NB_ERB_FREQS: usize = 2;
/// The running normalisations' time constant (seconds).
const NORM_TAU: f32 = 1.0;
/// Where the ERB normalisation starts (dB, first and last band).
const MEAN_NORM_INIT: [f32; 2] = [-60.0, -90.0];
/// Where the unit normalisation starts (first and last bin).
const UNIT_NORM_INIT: [f32; 2] = [0.001, 0.0001];

/// The Vorbis window of [`FFT`] samples.
pub fn window() -> Vec<f32> {
    let half = (FFT / 2) as f64;
    (0..FFT)
        .map(|i| {
            let s = (0.5 * std::f64::consts::PI * (i as f64 + 0.5) / half).sin();
            (0.5 * std::f64::consts::PI * s * s).sin() as f32
        })
        .collect()
}

fn freq2erb(hz: f32) -> f32 {
    9.265 * (hz / (24.7 * 9.265)).ln_1p()
}

fn erb2freq(erb: f32) -> f32 {
    24.7 * 9.265 * ((erb / 9.265).exp() - 1.0)
}

/// Bins per ERB band (sum [`BINS`]), as the reference's `erb_fb` lays them out.
pub fn erb_widths() -> Vec<usize> {
    let nyq = (SR / 2) as f32;
    let freq_width = SR as f32 / FFT as f32;
    let (lo, hi) = (freq2erb(0.0), freq2erb(nyq));
    let step = (hi - lo) / NB_ERB as f32;
    let mut erb = vec![0usize; NB_ERB];
    let (mut prev, mut over) = (0i64, 0i64);
    for (i, w) in erb.iter_mut().enumerate() {
        let f = erb2freq(lo + (i + 1) as f32 * step);
        let fb = (f / freq_width).round() as i64;
        let mut n = fb - prev - over;
        if n < MIN_NB_ERB_FREQS as i64 {
            over = MIN_NB_ERB_FREQS as i64 - n;
            n = MIN_NB_ERB_FREQS as i64;
        } else {
            over = 0;
        }
        *w = usize::try_from(n).unwrap_or(0);
        prev = fb;
    }
    if let Some(last) = erb.last_mut() {
        *last += 1;
    }
    let sum: usize = erb.iter().sum();
    if let Some(last) = erb.last_mut()
        && sum > BINS
    {
        *last = last.saturating_sub(sum - BINS);
    }
    erb
}

/// The running normalisations' decay per frame (the reference rounds it: 0.99 here).
pub fn norm_alpha() -> f32 {
    let a = (-(HOP as f32 / SR as f32) / NORM_TAU).exp();
    let mut precision = 3;
    loop {
        let p = 10f32.powi(precision);
        let r = (a * p).round() / p;
        if r < 1.0 || precision > 9 {
            return r.min(a);
        }
        precision += 1;
    }
}

fn linspace(a: f32, b: f32, n: usize) -> Vec<f32> {
    let step = if n > 1 { (b - a) / (n - 1) as f32 } else { 0.0 };
    (0..n).map(|i| a + i as f32 * step).collect()
}

/// A spectrogram: `frames × BINS` bins, frame-major.
pub type Spec = Vec<Complex32>;

/// The STFT of `x` (48 kHz mono): `x.len() / HOP` frames, frame `t` over samples
/// `[(t − 1)·HOP, (t + 1)·HOP)` (zeros before the start), as the reference's streaming analysis.
pub fn analysis(x: &[f32]) -> Spec {
    let w = window();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(FFT);
    let frames = x.len() / HOP;
    let norm = 1.0 / (FFT * FFT) as f32 * (2 * HOP) as f32;
    let mut out = Vec::with_capacity(frames * BINS);
    let mut buf = vec![Complex32::new(0.0, 0.0); FFT];
    let mut mem = vec![0f32; FFT - HOP];
    for t in 0..frames {
        let input = x.get(t * HOP..(t + 1) * HOP).unwrap_or_default();
        for (i, b) in buf.iter_mut().enumerate() {
            let s = if i < FFT - HOP { mem.get(i).copied().unwrap_or(0.0) } else { input.get(i - (FFT - HOP)).copied().unwrap_or(0.0) };
            *b = Complex32::new(s * w.get(i).copied().unwrap_or(0.0), 0.0);
        }
        mem.copy_from_slice(input.get(..FFT - HOP).unwrap_or(&[0.0; FFT - HOP]));
        fft.process(&mut buf);
        out.extend(buf.iter().take(BINS).map(|c| c * norm));
    }
    out
}

/// The inverse of [`analysis`]: `frames · HOP` samples (the input one hop late).
pub fn synthesis(spec: &[Complex32]) -> Vec<f32> {
    let w = window();
    let ifft = FftPlanner::<f32>::new().plan_fft_inverse(FFT);
    let frames = spec.len() / BINS;
    let mut out = Vec::with_capacity(frames * HOP);
    let mut buf = vec![Complex32::new(0.0, 0.0); FFT];
    let mut mem = vec![0f32; FFT - HOP];
    for frame in spec.as_chunks::<BINS>().0 {
        // The full Hermitian spectrum (the imaginary parts of DC and Nyquist drop out).
        for (k, b) in buf.iter_mut().enumerate() {
            *b = if k < BINS { frame.get(k).copied().unwrap_or_default() } else { frame.get(FFT - k).map_or_else(Complex32::default, |c| c.conj()) };
        }
        ifft.process(&mut buf);
        for (i, (m, b)) in mem.iter().zip(&buf).enumerate() {
            out.push(b.re * w.get(i).copied().unwrap_or(0.0) + m);
        }
        for (i, m) in mem.iter_mut().enumerate() {
            let j = HOP + i;
            *m = buf.get(j).map_or(0.0, |b| b.re) * w.get(j).copied().unwrap_or(0.0);
        }
    }
    out
}

/// The networks' inputs: `frames` frames of ERB features (`frames × NB_ERB`) and complex
/// features (`2 × frames × NB_DF`: real parts, then imaginary parts: the encoder's
/// `1 × 2 × S × 96`).
#[derive(Clone, Debug, PartialEq)]
pub struct Features {
    pub frames: usize,
    pub erb: Vec<f32>,
    pub cplx: Vec<f32>,
}

/// The features of `spec` as the reference computes them, unshifted.
pub fn features(spec: &[Complex32]) -> Features {
    let widths = erb_widths();
    let alpha = norm_alpha();
    let frames = spec.len() / BINS;
    let mut mean = linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], NB_ERB);
    let mut unit = linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], NB_DF);
    let mut erb = Vec::with_capacity(frames * NB_ERB);
    let mut re = Vec::with_capacity(frames * NB_DF);
    let mut im = Vec::with_capacity(frames * NB_DF);
    for frame in spec.as_chunks::<BINS>().0 {
        let mut k = 0;
        for (b, w) in widths.iter().enumerate() {
            let band = frame.get(k..k + w).unwrap_or_default();
            let e: f32 = band.iter().map(|c| (c.re * c.re + c.im * c.im) * (1.0 / *w as f32)).sum();
            let db = (e + 1e-10).log10() * 10.0;
            let s = mean.get_mut(b).map_or(0.0, |s| {
                *s = db * (1.0 - alpha) + *s * alpha;
                *s
            });
            erb.push((db - s) / 40.0);
            k += w;
        }
        for (c, s) in frame.iter().take(NB_DF).zip(unit.iter_mut()) {
            *s = c.norm() * (1.0 - alpha) + *s * alpha;
            let d = s.sqrt();
            re.push(c.re / d);
            im.push(c.im / d);
        }
    }
    re.extend(im);
    Features { frames, erb, cplx: re }
}

impl Features {
    /// The features the networks read for frame `t`: frame `t + CONV_LOOKAHEAD`'s (zeros past
    /// the end), the model's `pad_feat`.
    pub fn ahead(&self) -> Features {
        let n = self.frames;
        let shift = |v: &[f32], width: usize, planes: usize| {
            let mut out = vec![0f32; v.len()];
            for p in 0..planes {
                for t in 0..n.saturating_sub(CONV_LOOKAHEAD) {
                    let (src, dst) = ((p * n + t + CONV_LOOKAHEAD) * width, (p * n + t) * width);
                    if let (Some(s), Some(d)) = (v.get(src..src + width), out.get_mut(dst..dst + width)) {
                        d.copy_from_slice(s);
                    }
                }
            }
            out
        };
        Features { frames: n, erb: shift(&self.erb, NB_ERB, 1), cplx: shift(&self.cplx, NB_DF, 2) }
    }
}

/// What the networks give per frame: ERB gains (`frames × NB_ERB`) and deep-filter
/// coefficients (`frames × NB_DF × DF_ORDER × 2`: tap-major real / imaginary pairs, the decoder's
/// `1 × S × 96 × 10`).
#[derive(Clone, Debug, PartialEq)]
pub struct Gains {
    pub erb: Vec<f32>,
    pub coefs: Vec<f32>,
}

/// The enhanced spectrum: `spec` scaled by its bands' gains, the first [`NB_DF`] bins deep
/// filtered, then `atten_limit_db` (> 0) of the noisy spectrum mixed back in.
pub fn enhance_spec(spec: &[Complex32], g: &Gains, atten_limit_db: Option<f32>) -> Spec {
    let widths = erb_widths();
    let frames = spec.len() / BINS;
    let mut out = spec.to_vec();
    let at = |t: i64, k: usize| -> Complex32 {
        if t < 0 || t as usize >= frames {
            return Complex32::default();
        }
        spec.get(t as usize * BINS + k).copied().unwrap_or_default()
    };
    for (t, frame) in out.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
        let mut k = 0;
        for (b, w) in widths.iter().enumerate() {
            let gain = g.erb.get(t * NB_ERB + b).copied().unwrap_or(0.0);
            for c in frame.iter_mut().skip(k).take(*w) {
                *c *= gain;
            }
            k += w;
        }
        for (f, c) in frame.iter_mut().take(NB_DF).enumerate() {
            let mut acc = Complex32::default();
            for n in 0..DF_ORDER {
                let i = ((t * NB_DF + f) * DF_ORDER + n) * 2;
                let (Some(re), Some(im)) = (g.coefs.get(i), g.coefs.get(i + 1)) else { continue };
                acc += at(t as i64 - (DF_ORDER - 1 - DF_LOOKAHEAD) as i64 + n as i64, f) * Complex32::new(*re, *im);
            }
            *c = acc;
        }
    }
    if let Some(db) = atten_limit_db.filter(|d| d.is_finite() && d.abs() > 0.0) {
        let lim = 10f32.powf(-db.abs() / 20.0);
        for (o, s) in out.iter_mut().zip(spec) {
            *o = s * lim + *o * (1.0 - lim);
        }
    }
    out
}

/// The three networks, as one call from features to gains (the ONNX sessions in the worker; a
/// stand-in in tests).
pub trait Nets {
    fn run(&self, f: &Features) -> Result<Gains, JobError>;
}

/// Enhance 48 kHz mono `x` (the reference's `enhance` with its padding): the result has `x`'s
/// length and timing. `progress(fraction)` between the stages (no model held: a checkpoint);
/// an error from it stops.
pub fn enhance(x: &[f32], nets: &dyn Nets, atten_limit_db: Option<f32>, progress: &mut dyn FnMut(f64) -> Result<(), JobError>) -> Result<Vec<f32>, JobError> {
    if x.is_empty() {
        return Ok(vec![]);
    }
    let mut padded = Vec::with_capacity(x.len() + FFT);
    padded.extend_from_slice(x);
    padded.resize(x.len() + FFT, 0.0);
    let spec = analysis(&padded);
    let f = features(&spec).ahead();
    progress(0.1)?;
    let g = nets.run(&f)?;
    if g.erb.len() != f.frames * NB_ERB || g.coefs.len() != f.frames * NB_DF * DF_ORDER * 2 {
        return Err(JobError::internal(format!("the networks answered {} gains and {} coefficients for {} frames", g.erb.len(), g.coefs.len(), f.frames)));
    }
    progress(0.8)?;
    let y = synthesis(&enhance_spec(&spec, &g, atten_limit_db));
    progress(1.0)?;
    let d = FFT - HOP;
    let mut out = y.get(d..).unwrap_or_default().to_vec();
    out.resize(x.len(), 0.0);
    Ok(out)
}

#[cfg(test)]
#[path = "dfn_tests.rs"]
mod tests;

//! Whisper's log-mel front end, as faster-whisper's `FeatureExtractor` computes it: 16 kHz,
//! 25 ms periodic Hann windows every 10 ms, centred with reflection, 400-point power spectrum
//! without the last frame, Slaney mel filters (librosa `htk=False, norm="slaney"`; 80 or 128
//! bins), `log10(max(x, 1e-10))`, floored at the maximum − 8, then `(x + 4) / 4`. The maximum is
//! taken over the whole input (faster-whisper computes the features of a whole file at once and
//! slices its 30 s windows from them).

use candle_core::{D, Device, Tensor};

use crate::speech::dsp::{Pad, Stft, hann};

pub const RATE: usize = 16_000;
pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
/// Frames in one 30 s window.
pub const WINDOW_FRAMES: usize = 3000;
/// Samples in one 30 s window.
pub const WINDOW_SAMPLES: usize = WINDOW_FRAMES * HOP;
/// Frames per block when computing long inputs (bounds the STFT's temporary memory).
const BLOCK: usize = 6000;

/// The Slaney mel filterbank, `n_mels × bins` row-major (faster-whisper's `get_mel_filters`).
pub fn filters(n_mels: usize) -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let fft_freqs: Vec<f64> = (0..bins).map(|k| k as f64 * RATE as f64 / N_FFT as f64).collect();
    let (min_mel, max_mel) = (0.0f64, 45.245_640_471_924_965f64);
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4f64.ln() / 27.0;
    let freqs: Vec<f64> = (0..n_mels + 2)
        .map(|i| {
            let m = min_mel + (max_mel - min_mel) * i as f64 / (n_mels + 1) as f64;
            if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m }
        })
        .collect();
    let mut w = vec![0f32; n_mels * bins];
    for i in 0..n_mels {
        let (Some(&lo), Some(&mid), Some(&hi)) = (freqs.get(i), freqs.get(i + 1), freqs.get(i + 2)) else { continue };
        let enorm = 2.0 / (hi - lo);
        for (k, f) in fft_freqs.iter().enumerate() {
            let lower = (f - lo) / (mid - lo);
            let upper = (hi - f) / (hi - mid);
            if let Some(c) = w.get_mut(i * bins + k) {
                *c = (lower.min(upper).max(0.0) * enorm) as f32;
            }
        }
    }
    w
}

/// The front end on one device.
pub struct Mel {
    pub n_mels: usize,
    stft: Stft,
    /// `bins × n_mels`.
    filters: Tensor,
}

impl Mel {
    pub fn new(n_mels: usize, device: &Device) -> candle_core::Result<Mel> {
        let stft = Stft::new(N_FFT, HOP, &hann(N_FFT, true), true, Pad::Reflect, device)?;
        let filters = Tensor::from_vec(filters(n_mels), (n_mels, N_FFT / 2 + 1), device)?.t()?.contiguous()?;
        Ok(Mel { n_mels, stft, filters })
    }

    /// Frames for `len` samples (the STFT's last frame is dropped).
    pub fn frame_count(len: usize) -> usize {
        len / HOP
    }

    /// The normalised log-mel of 16 kHz mono `x`: `n_mels × frames` (f32, on the device).
    pub fn log_mel(&self, x: &[f32]) -> candle_core::Result<Tensor> {
        let frames = Self::frame_count(x.len());
        let device = self.filters.device();
        if frames == 0 {
            return Tensor::zeros((self.n_mels, 0), candle_core::DType::F32, device);
        }
        let mut blocks = Vec::with_capacity(frames.div_ceil(BLOCK));
        let mut f0 = 0;
        while f0 < frames {
            let f1 = (f0 + BLOCK).min(frames);
            let power = self.stft.power_range(x, f0, f1)?;
            let mel = power.matmul(&self.filters)?;
            blocks.push((mel.clamp(1e-10, f64::INFINITY)?.log()? * (1.0 / std::f64::consts::LN_10))?);
            f0 = f1;
        }
        let log = Tensor::cat(&blocks, 0)?;
        let floor = (log.max_keepdim(D::Minus1)?.max_keepdim(0)? - 8.0)?;
        let log = log.broadcast_maximum(&floor)?;
        ((log + 4.0)? / 4.0)?.t()?.contiguous()
    }
}

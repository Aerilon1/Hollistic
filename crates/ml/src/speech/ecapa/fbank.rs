//! speechbrain's `Fbank(n_mels=80)` front end and its sentence mean normalisation, as the ECAPA
//! speaker model was trained with: 16 kHz, 25 ms periodic Hamming windows every 10 ms, centred
//! with zero padding, 400-point power spectrum, 80 triangular mel filters (mel = 2595·log10(1 +
//! f/700), 0–8000 Hz, symmetric triangles whose half-width is the gap to the lower neighbour),
//! `10·log10(max(x, 1e-10))`, floored at the utterance's maximum − 80 dB; then the per-bin mean
//! over the utterance is subtracted.

use candle_core::{D, Device, Tensor};

use crate::speech::dsp::{Pad, Stft, hamming};

pub const N_FFT: usize = 400;
pub const HOP: usize = 160;
pub const N_MELS: usize = 80;
const RATE: f64 = 16_000.0;
const AMIN: f64 = 1e-10;
const TOP_DB: f64 = 80.0;

fn to_mel(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn to_hz(mel: f64) -> f64 {
    700.0 * (10f64.powf(mel / 2595.0) - 1.0)
}

/// The `bins × 80` filterbank matrix (speechbrain `Filterbank`, triangular, frozen).
pub fn mel_matrix() -> Vec<f32> {
    let bins = N_FFT / 2 + 1;
    let (lo, hi) = (to_mel(0.0), to_mel(RATE / 2.0));
    let hz: Vec<f64> = (0..N_MELS + 2).map(|i| to_hz(lo + (hi - lo) * i as f64 / (N_MELS + 1) as f64)).collect();
    let mut m = vec![0f32; bins * N_MELS];
    for j in 0..N_MELS {
        let (Some(below), Some(centre)) = (hz.get(j), hz.get(j + 1)) else { continue };
        let band = centre - below;
        for b in 0..bins {
            let f = (RATE / 2.0) * b as f64 / (bins - 1) as f64;
            let slope = (f - centre) / band;
            let v = (slope + 1.0).min(1.0 - slope).max(0.0);
            if let Some(c) = m.get_mut(b * N_MELS + j) {
                *c = v as f32;
            }
        }
    }
    m
}

/// The front end on one device.
pub struct Fbank {
    stft: Stft,
    /// `bins × 80`.
    mel: Tensor,
}

impl Fbank {
    pub fn new(device: &Device) -> candle_core::Result<Fbank> {
        let stft = Stft::new(N_FFT, HOP, &hamming(N_FFT, true), true, Pad::Zeros, device)?;
        let mel = Tensor::from_vec(mel_matrix(), (N_FFT / 2 + 1, N_MELS), device)?;
        Ok(Fbank { stft, mel })
    }

    /// Log-mel frames of 16 kHz mono `x`: `T × 80`, before normalisation.
    pub fn features(&self, x: &[f32]) -> candle_core::Result<Tensor> {
        let power = self.stft.power(x)?;
        let mel = power.matmul(&self.mel)?;
        let db = (mel.clamp(AMIN, f64::INFINITY)?.log()? * (10.0 / std::f64::consts::LN_10))?;
        let floor = (db.max_keepdim(D::Minus1)?.max_keepdim(0)? - TOP_DB)?;
        db.broadcast_maximum(&floor)
    }

    /// Features with the utterance's mean removed per bin, as the network reads them:
    /// `80 × T` (channels first).
    pub fn normalised(&self, x: &[f32]) -> candle_core::Result<Tensor> {
        let f = self.features(x)?;
        let mean = f.mean_keepdim(0)?;
        f.broadcast_sub(&mean)?.t()?.contiguous()
    }
}

//! The spectrum the EQ graphs draw behind their curve: a Hann-windowed real FFT
//! through `rustfft` (`rustfft` only, never `realfft`), in dB relative to full scale,
//! and a 1/6-octave smoothing for display.
//!
//! The real transform is the half-size complex trick: the `N` real samples are packed as `N / 2`
//! complex numbers (`x[2n] + i·x[2n+1]`), one complex FFT of that size runs, and the even / odd
//! parts are unscrambled with the twiddles `e^(-2πik/N)`. Upstream's `generate3::fft` (Audio
//! Spectrum) stays private and untouched.

use std::f64::consts::TAU;

use rustfft::num_complex::Complex;

// The real FFT moved to `audio_stft` (the restoration effects share it).
use crate::audio_stft::RealFft;

/// The lowest level a bin reports (silence).
pub const FLOOR_DB: f32 = -120.0;

/// The smoothing the EQ graphs use: a sixth of an octave.
pub const DISPLAY_OCTAVES: f64 = 1.0 / 6.0;

/// A planned real FFT of a fixed size (a power of two) with its window.
pub struct Spectrum {
    size: usize,
    window: Vec<f64>,
    /// 2 / Σ window: a full-scale sine reads 0 dB.
    scale: f64,
    fft: RealFft,
}

impl Spectrum {
    /// A transform of `size` samples (rounded up to a power of two, at least 16).
    pub fn new(size: usize) -> Spectrum {
        let size = size.max(16).next_power_of_two();
        let window: Vec<f64> = (0..size).map(|n| 0.5 - 0.5 * (TAU * n as f64 / size as f64).cos()).collect();
        let sum: f64 = window.iter().sum();
        Spectrum { size, window, scale: if sum > 0.0 { 2.0 / sum } else { 0.0 }, fft: RealFft::new(size) }
    }

    /// Samples per transform.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Number of bins a transform returns (`size / 2 + 1`: DC … Nyquist).
    pub fn bins(&self) -> usize {
        self.size / 2 + 1
    }

    /// The centre frequency (Hz) of `bin` at sample rate `rate`.
    pub fn bin_hz(&self, bin: usize, rate: u32) -> f64 {
        bin as f64 * f64::from(rate) / self.size as f64
    }

    /// The bin nearest to `hz` at sample rate `rate`.
    pub fn bin_of(&self, hz: f64, rate: u32) -> usize {
        if !hz.is_finite() || rate == 0 {
            return 0;
        }
        ((hz * self.size as f64 / f64::from(rate)).round().max(0.0) as usize).min(self.size / 2)
    }

    /// The `size / 2 + 1` bins of the DFT of `x` (the first `size` samples; zero-padded when
    /// shorter), unwindowed and unscaled.
    pub fn real_fft(&self, x: &[f64]) -> Vec<Complex<f64>> {
        self.fft.forward(x)
    }

    /// The level (dB, 0 = a full-scale sine) of each bin of the mono sum of interleaved stereo
    /// `stereo`, Hann-windowed (the first `size` frames; zero-padded when shorter). Silence reads
    /// [`FLOOR_DB`].
    pub fn magnitudes_db(&self, stereo: &[f32]) -> Vec<f32> {
        let x: Vec<f64> = (0..self.size)
            .map(|n| {
                let (l, r) = (stereo.get(2 * n).copied().unwrap_or(0.0), stereo.get(2 * n + 1).copied().unwrap_or(0.0));
                0.5 * (f64::from(l) + f64::from(r)) * self.window[n]
            })
            .collect();
        self.real_fft(&x).iter().map(|c| (20.0 * (c.norm() * self.scale).max(1e-12).log10()).max(f64::from(FLOOR_DB)) as f32).collect()
    }

    /// `db` (one level per bin) averaged in power over a window of `octaves` octaves centred on
    /// each bin (at least the bin itself): the display smoothing.
    pub fn smooth_db(&self, db: &[f32], octaves: f64) -> Vec<f32> {
        let n = db.len();
        // Prefix sums of power: sum[i] = Σ power[0 .. i].
        let mut sum = Vec::with_capacity(n + 1);
        sum.push(0.0f64);
        for v in db {
            let last = sum.last().copied().unwrap_or(0.0);
            sum.push(last + 10f64.powf(f64::from(*v) / 10.0));
        }
        let half = 2f64.powf(octaves.abs() / 2.0);
        (0..n)
            .map(|k| {
                let lo = ((k as f64 / half).floor() as usize).min(k);
                let hi = ((k as f64 * half).ceil() as usize).clamp(k, n - 1);
                let mean = (sum[hi + 1] - sum[lo]) / (hi - lo + 1) as f64;
                (10.0 * mean.max(1e-12).log10()).max(f64::from(FLOOR_DB)) as f32
            })
            .collect()
    }

    /// [`Spectrum::magnitudes_db`] smoothed by [`DISPLAY_OCTAVES`]: what the EQ graphs draw.
    pub fn display_db(&self, stereo: &[f32]) -> Vec<f32> {
        self.smooth_db(&self.magnitudes_db(stereo), DISPLAY_OCTAVES)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustfft::FftPlanner;

    const SR: u32 = 48_000;

    fn sine(frames: usize, hz: f64, amp: f64) -> Vec<f32> {
        (0..frames)
            .flat_map(|i| {
                let v = (amp * (TAU * hz * i as f64 / f64::from(SR)).sin()) as f32;
                [v, v]
            })
            .collect()
    }

    #[test]
    fn a_1_khz_sine_peaks_in_the_1_khz_bin() {
        let sp = Spectrum::new(4096);
        let db = sp.magnitudes_db(&sine(4096, 1000.0, 0.5));
        assert_eq!(db.len(), sp.bins());
        let peak = db.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
        let want = sp.bin_of(1000.0, SR);
        assert!(peak.abs_diff(want) <= 1, "peak in bin {peak}, 1 kHz is bin {want}");
        // A 0.5-amplitude sine is -6 dBFS; the Hann window's scalloping costs at most 1.5 dB.
        assert!((-7.6..=-5.9).contains(&db[peak]), "{} dB", db[peak]);
        // Far from the tone the Hann window leaves almost nothing.
        assert!(db[sp.bin_of(10_000.0, SR)] < -90.0, "{}", db[sp.bin_of(10_000.0, SR)]);
        assert!((sp.bin_hz(want, SR) - 1000.0).abs() < sp.bin_hz(1, SR));
    }

    #[test]
    fn the_half_size_trick_equals_a_full_complex_fft() {
        let sp = Spectrum::new(1024);
        let x: Vec<f64> = (0..1024).map(|i| ((i * 7919 % 1013) as f64 / 1013.0 - 0.5) + (TAU * 31.0 * i as f64 / 1024.0).sin()).collect();
        let fast = sp.real_fft(&x);
        let mut full: Vec<Complex<f64>> = x.iter().map(|v| Complex::new(*v, 0.0)).collect();
        FftPlanner::<f64>::new().plan_fft_forward(1024).process(&mut full);
        assert_eq!(fast.len(), 513);
        for (k, f) in fast.iter().enumerate() {
            assert!((f - full[k]).norm() < 1e-9, "bin {k}: {f} vs {}", full[k]);
        }
    }

    #[test]
    fn silence_reads_the_floor_and_odd_sizes_round_up() {
        let sp = Spectrum::new(1000);
        assert_eq!(sp.size(), 1024);
        assert!(sp.magnitudes_db(&[]).iter().all(|v| *v == FLOOR_DB));
        // Non-finite samples read as silence.
        assert!(sp.magnitudes_db(&[f32::NAN; 64]).iter().all(|v| v.is_finite()));
    }

    #[test]
    fn smoothing_keeps_a_flat_spectrum_and_spreads_a_peak() {
        let sp = Spectrum::new(4096);
        let flat = vec![-40.0f32; sp.bins()];
        assert!(sp.smooth_db(&flat, DISPLAY_OCTAVES).iter().all(|v| (v + 40.0).abs() < 1e-3));
        let mut peak = vec![FLOOR_DB; sp.bins()];
        let k = sp.bin_of(5000.0, SR);
        peak[k] = 0.0;
        let s = sp.smooth_db(&peak, DISPLAY_OCTAVES);
        // The bins next to it (within a twelfth of an octave: about 25 bins at 5 kHz) now carry some.
        assert!(s[k + 2] > -40.0 && s[k - 2] > -40.0, "{} {}", s[k - 2], s[k + 2]);
        assert!(s[k] < 0.0 && s[k] > -30.0);
        // Far away stays at the floor.
        assert!(s[sp.bin_of(500.0, SR)] <= FLOOR_DB + 0.01);
    }
}

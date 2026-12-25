//! The short-time Fourier transform the restoration effects share:
//! [`RealFft`] (the half-size complex trick on `rustfft`,
//! also behind the [`crate::audio_spectrum::Spectrum`]) and [`Stft`], √Hann
//! analysis and synthesis windows with weighted overlap-add at a quarter-frame hop, normalised so
//! analyse → synthesise is the identity away from the edges.
//!
//! Frames sit on an absolute grid: frame `j` starts at sample `j · hop` of the domain, so a span's
//! frames are the same however it was asked for (the `origin` of [`Stft::analyse`]).

use std::f64::consts::TAU;
use std::sync::Arc;

use rustfft::num_complex::Complex;
use rustfft::{Fft, FftPlanner};

/// A planned real FFT of an even size: `N` real samples packed as `N / 2` complex numbers, one
/// complex FFT of that size, the even / odd parts unscrambled with the twiddles `e^(-2πik/N)`.
pub struct RealFft {
    size: usize,
    fwd: Arc<dyn Fft<f64>>,
    inv: Arc<dyn Fft<f64>>,
    /// `e^(-2πik/N)` for `k` in `0 ..= N / 2`.
    twiddle: Vec<Complex<f64>>,
}

impl RealFft {
    /// A transform of `size` samples (rounded up to an even number, at least 4).
    pub fn new(size: usize) -> RealFft {
        let size = size.max(4).next_multiple_of(2);
        let half = size / 2;
        let mut planner = FftPlanner::<f64>::new();
        let twiddle = (0..=half).map(|k| Complex::from_polar(1.0, -TAU * k as f64 / size as f64)).collect();
        RealFft { size, fwd: planner.plan_fft_forward(half), inv: planner.plan_fft_inverse(half), twiddle }
    }

    /// Samples per transform.
    pub fn size(&self) -> usize {
        self.size
    }

    /// The `size / 2 + 1` bins of the DFT of `x` (the first `size` samples; zero-padded when
    /// shorter, non-finite samples read as 0), unscaled.
    pub fn forward(&self, x: &[f64]) -> Vec<Complex<f64>> {
        let half = self.size / 2;
        let at = |i: usize| x.get(i).copied().filter(|v| v.is_finite()).unwrap_or(0.0);
        let mut z: Vec<Complex<f64>> = (0..half).map(|n| Complex::new(at(2 * n), at(2 * n + 1))).collect();
        self.fwd.process(&mut z);
        (0..=half)
            .map(|k| {
                let zk = z[k % half];
                let zc = z[(half - k) % half].conj();
                let even = (zk + zc) * 0.5;
                // (zk − zc) / 2i
                let d = (zk - zc) * 0.5;
                let odd = Complex::new(d.im, -d.re);
                even + self.twiddle[k] * odd
            })
            .collect()
    }

    /// The `size` real samples whose DFT is `bins` (`size / 2 + 1` of them; missing ones read as 0):
    /// the inverse of [`RealFft::forward`], scaled so `inverse(forward(x)) == x`.
    pub fn inverse(&self, bins: &[Complex<f64>]) -> Vec<f64> {
        let half = self.size / 2;
        let at = |k: usize| bins.get(k).copied().unwrap_or_default();
        let mut z: Vec<Complex<f64>> = (0..half)
            .map(|k| {
                let xk = at(k);
                let xc = at(half - k).conj();
                let even = (xk + xc) * 0.5;
                let odd = (xk - xc) * 0.5 * self.twiddle[k].conj();
                // even + i·odd
                even + Complex::new(-odd.im, odd.re)
            })
            .collect();
        self.inv.process(&mut z);
        let s = 1.0 / half as f64;
        z.iter().flat_map(|c| [c.re * s, c.im * s]).collect()
    }
}

/// The frames of one span: frame `first + i` is `bins[i]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frames {
    /// The grid index of the first frame (it starts at sample `first · hop`).
    pub first: i64,
    pub bins: Vec<Vec<Complex<f64>>>,
}

/// A short-time Fourier transform (see the module docs).
pub struct Stft {
    fft: RealFft,
    hop: usize,
    /// √Hann (periodic), both windows.
    window: Vec<f64>,
    /// Σ window² over the overlapping frames at one sample (constant for hop = size / 4).
    norm: f64,
}

impl Stft {
    /// Frames of `size` samples (even, at least 8) every `hop` samples (normally `size / 4`).
    pub fn new(size: usize, hop: usize) -> Stft {
        let fft = RealFft::new(size.max(8));
        let size = fft.size();
        let hop = hop.clamp(1, size);
        let window: Vec<f64> = (0..size).map(|n| (0.5 - 0.5 * (TAU * n as f64 / size as f64).cos()).sqrt()).collect();
        // The overlap-add of the squared window at any sample: Σ_j w²(n + j·hop).
        let norm: f64 = (0..size).step_by(hop).map(|n| window[n] * window[n]).sum();
        Stft { fft, hop, window, norm: if norm > 0.0 { norm } else { 1.0 } }
    }

    pub fn size(&self) -> usize {
        self.fft.size()
    }

    pub fn hop(&self) -> usize {
        self.hop
    }

    /// Bins per frame (`size / 2 + 1`).
    pub fn bins(&self) -> usize {
        self.size() / 2 + 1
    }

    /// The analysis window (√Hann).
    pub fn window(&self) -> &[f64] {
        &self.window
    }

    /// The FFT behind it.
    pub fn fft(&self) -> &RealFft {
        &self.fft
    }

    /// The grid frames that overlap `x` (sample 0 of `x` is sample `origin` of the domain;
    /// samples outside `x` read as 0), windowed and transformed.
    pub fn analyse(&self, x: &[f64], origin: i64) -> Frames {
        let (size, hop) = (self.size() as i64, self.hop as i64);
        let end = origin + x.len() as i64;
        // Frames j with j·hop < end and j·hop + size > origin.
        let first = (origin - size).div_euclid(hop) + 1;
        let last = (end - 1).div_euclid(hop);
        let mut bins = Vec::with_capacity(usize::try_from(last - first + 1).unwrap_or(0));
        let mut frame = vec![0.0f64; self.size()];
        for j in first..=last {
            let s = j * hop;
            for (n, f) in frame.iter_mut().enumerate() {
                let i = s + n as i64 - origin;
                let v = usize::try_from(i).ok().and_then(|i| x.get(i)).copied().unwrap_or(0.0);
                *f = v * self.window[n];
            }
            bins.push(self.fft.forward(&frame));
        }
        Frames { first, bins }
    }

    /// The weighted overlap-add of `frames` over `len` samples from domain sample `origin`.
    pub fn synthesise(&self, frames: &Frames, origin: i64, len: usize) -> Vec<f64> {
        let hop = self.hop as i64;
        let mut out = vec![0.0f64; len];
        let scale = 1.0 / self.norm;
        for (k, b) in frames.bins.iter().enumerate() {
            let s = (frames.first + k as i64) * hop;
            let y = self.fft.inverse(b);
            for (n, v) in y.iter().enumerate() {
                let i = s + n as i64 - origin;
                if let Some(o) = usize::try_from(i).ok().and_then(|i| out.get_mut(i)) {
                    *o += v * self.window[n] * scale;
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    #[test]
    fn real_fft_inverse_undoes_forward() {
        let f = RealFft::new(1920);
        let x = noise(1920, 3);
        let y = f.inverse(&f.forward(&x));
        let d = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(d < 1e-12, "{d}");
    }

    #[test]
    fn stft_round_trip_is_identity() {
        let st = Stft::new(2048, 512);
        let x = noise(48_000, 7);
        let y = st.synthesise(&st.analyse(&x, 0), 0, x.len());
        // Away from the edges (one frame each side) the round trip is exact.
        let d = x[2048..x.len() - 2048].iter().zip(&y[2048..y.len() - 2048]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(d <= 1e-6, "{d}");
        // A rate-scaled size (4 × 10 ms at 48 kHz) too.
        let st = Stft::new(1920, 480);
        let y = st.synthesise(&st.analyse(&x, 0), 0, x.len());
        let d = x[1920..x.len() - 1920].iter().zip(&y[1920..y.len() - 1920]).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        assert!(d <= 1e-6, "{d}");
    }

    #[test]
    fn frames_are_on_an_absolute_grid() {
        let st = Stft::new(1024, 256);
        let x = noise(20_000, 11);
        // Two overlapping spans of the same domain: [1000, 9000) and [5000, 20000).
        let a = st.analyse(&x[1000..9000], 1000);
        let b = st.analyse(&x[5000..], 5000);
        let mut shared = 0;
        for (ka, fa) in a.bins.iter().enumerate() {
            let j = a.first + ka as i64;
            let start = j * 256;
            // Frames wholly inside both spans.
            if start < 5000 || start + 1024 > 9000 {
                continue;
            }
            let fb = &b.bins[usize::try_from(j - b.first).unwrap()];
            assert_eq!(fa, fb, "frame {j}");
            shared += 1;
        }
        assert!(shared >= 10, "{shared}");
    }
}

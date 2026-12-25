//! Short-time Fourier analysis shared by the speech front ends (the speechbrain filterbank of
//! the ECAPA embedding, the Whisper log-mel).
//!
//! The power spectrum is one matrix product: the frames (`T × n_fft`, raw samples) times a
//! windowed DFT basis (`n_fft × 2·bins`, cosine and sine columns), so it runs on whatever
//! device the model uses (GPU included) through Candle's GEMM. Results match `torch.stft`
//! (`onesided`, unnormalised) to float32 rounding.

use candle_core::{DType, Device, Tensor};

/// How the signal is extended at both ends when frames are centred.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pad {
    /// Zeros (`torch.stft(pad_mode="constant")`, speechbrain).
    Zeros,
    /// Mirror without repeating the edge sample (`"reflect"`, Whisper).
    Reflect,
}

/// `n` samples of a Hann window (`periodic`: as `torch.hann_window(n)`, the default).
pub fn hann(n: usize, periodic: bool) -> Vec<f32> {
    cosine_window(n, periodic, 0.5, 0.5)
}

/// `n` samples of a Hamming window (`periodic`: as `torch.hamming_window(n)`).
pub fn hamming(n: usize, periodic: bool) -> Vec<f32> {
    cosine_window(n, periodic, 0.54, 0.46)
}

fn cosine_window(n: usize, periodic: bool, a: f64, b: f64) -> Vec<f32> {
    if n <= 1 {
        return vec![1.0; n];
    }
    let den = if periodic { n } else { n - 1 } as f64;
    (0..n).map(|i| (a - b * (2.0 * std::f64::consts::PI * i as f64 / den).cos()) as f32).collect()
}

/// Index `i` (may lie outside `0..len`) of a signal mirrored at both ends without repeating
/// the edge samples (`torch` / `numpy` "reflect", applied repeatedly for very short signals).
pub fn reflect_index(i: i64, len: usize) -> usize {
    let n = len as i64;
    if n <= 1 {
        return 0;
    }
    let period = 2 * (n - 1);
    let m = i.rem_euclid(period);
    (if m < n { m } else { period - m }) as usize
}

/// A short-time Fourier transform's framing and windowed DFT basis.
pub struct Stft {
    pub n_fft: usize,
    pub hop: usize,
    pub center: bool,
    pub pad: Pad,
    /// `n_fft × 2·bins`: `w[n]·cos(2πkn/N)` then `-w[n]·sin(2πkn/N)`.
    basis: Tensor,
}

impl Stft {
    /// `window` must have `n_fft` samples.
    pub fn new(n_fft: usize, hop: usize, window: &[f32], center: bool, pad: Pad, device: &Device) -> candle_core::Result<Stft> {
        if window.len() != n_fft || n_fft == 0 || hop == 0 {
            candle_core::bail!("STFT: window of {} samples for n_fft {n_fft}, hop {hop}", window.len());
        }
        let bins = n_fft / 2 + 1;
        let mut basis = vec![0f32; n_fft * 2 * bins];
        for (n, w) in window.iter().enumerate() {
            let w = f64::from(*w);
            for k in 0..bins {
                // (k·n) mod N keeps the angle small and exact.
                let angle = 2.0 * std::f64::consts::PI * ((k * n) % n_fft) as f64 / n_fft as f64;
                if let Some(c) = basis.get_mut(n * 2 * bins + k) {
                    *c = (w * angle.cos()) as f32;
                }
                if let Some(s) = basis.get_mut(n * 2 * bins + bins + k) {
                    *s = (-w * angle.sin()) as f32;
                }
            }
        }
        let basis = Tensor::from_vec(basis, (n_fft, 2 * bins), device)?;
        Ok(Stft { n_fft, hop, center, pad, basis })
    }

    pub fn bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Frames for a signal of `len` samples (as `torch.stft`).
    pub fn frame_count(&self, len: usize) -> usize {
        if self.center {
            len / self.hop + 1
        } else if len < self.n_fft {
            0
        } else {
            (len - self.n_fft) / self.hop + 1
        }
    }

    /// The frames (`T × n_fft`, row-major), unwindowed (the window is in the basis).
    pub fn frames(&self, x: &[f32]) -> Vec<f32> {
        self.frames_range(x, 0, self.frame_count(x.len()))
    }

    /// Frames `f0..f1` of `x` (clamped to the frame count), as [`Stft::frames`] would give them.
    pub fn frames_range(&self, x: &[f32], f0: usize, f1: usize) -> Vec<f32> {
        let f1 = f1.min(self.frame_count(x.len()));
        let f0 = f0.min(f1);
        let half = if self.center { (self.n_fft / 2) as i64 } else { 0 };
        let len = x.len();
        let mut out = vec![0f32; (f1 - f0) * self.n_fft];
        for (k, row) in out.chunks_exact_mut(self.n_fft).enumerate() {
            let f = f0 + k;
            let start = (f * self.hop) as i64 - half;
            if start >= 0 && start as usize + self.n_fft <= len {
                if let Some(src) = x.get(start as usize..start as usize + self.n_fft) {
                    row.copy_from_slice(src);
                }
                continue;
            }
            for (n, v) in row.iter_mut().enumerate() {
                let i = start + n as i64;
                *v = if i >= 0 && (i as usize) < len {
                    x.get(i as usize).copied().unwrap_or(0.0)
                } else {
                    match self.pad {
                        Pad::Zeros => 0.0,
                        Pad::Reflect => x.get(reflect_index(i, len)).copied().unwrap_or(0.0),
                    }
                };
            }
        }
        out
    }

    /// The power spectrum `|X|²` of `x`, `T × bins` (f32, on the basis' device).
    pub fn power(&self, x: &[f32]) -> candle_core::Result<Tensor> {
        self.power_range(x, 0, self.frame_count(x.len()))
    }

    /// Rows `f0..f1` of [`Stft::power`] (clamped to the frame count), for long signals taken a
    /// block at a time.
    pub fn power_range(&self, x: &[f32], f0: usize, f1: usize) -> candle_core::Result<Tensor> {
        let f1 = f1.min(self.frame_count(x.len()));
        let t = f1.saturating_sub(f0);
        let bins = self.bins();
        if t == 0 {
            return Tensor::zeros((0, bins), DType::F32, self.basis.device());
        }
        let frames = Tensor::from_vec(self.frames_range(x, f0, f1), (t, self.n_fft), self.basis.device())?;
        let spec = frames.matmul(&self.basis)?;
        let re = spec.narrow(1, 0, bins)?;
        let im = spec.narrow(1, bins, bins)?;
        re.sqr()? + im.sqr()?
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_match_torch() {
        // torch.hamming_window(4) = [0.08, 0.54, 1.0, 0.54]; hann(4) = [0, 0.5, 1, 0.5].
        let h = hamming(4, true);
        for (a, b) in h.iter().zip([0.08f32, 0.54, 1.0, 0.54]) {
            assert!((a - b).abs() < 1e-6, "{h:?}");
        }
        let h = hann(4, true);
        for (a, b) in h.iter().zip([0.0f32, 0.5, 1.0, 0.5]) {
            assert!((a - b).abs() < 1e-6, "{h:?}");
        }
        assert_eq!(hann(5, false)[4], 0.0);
        assert_eq!(hann(1, true), vec![1.0]);
    }

    #[test]
    fn reflection_mirrors_without_the_edge() {
        // [a b c d] reflected: … c b | a b c d | c b a …
        let got: Vec<usize> = (-3..7).map(|i| reflect_index(i, 4)).collect();
        assert_eq!(got, vec![3, 2, 1, 0, 1, 2, 3, 2, 1, 0]);
        assert_eq!(reflect_index(-5, 1), 0);
    }

    #[test]
    fn the_power_spectrum_is_a_dft() {
        let dev = Device::Cpu;
        let n = 16;
        let stft = Stft::new(n, 4, &vec![1.0; n], true, Pad::Reflect, &dev).unwrap();
        // A cosine on bin 2 puts N²/4 into bin 2 of every interior frame and nothing elsewhere.
        let x: Vec<f32> = (0..64).map(|i| (2.0 * std::f32::consts::PI * 2.0 * i as f32 / n as f32).cos()).collect();
        let p = stft.power(&x).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(p.len(), 64 / 4 + 1);
        for row in &p[2..14] {
            for (k, v) in row.iter().enumerate() {
                let want = if k == 2 { (n * n / 4) as f32 } else { 0.0 };
                assert!((v - want).abs() < 1e-3, "bin {k}: {v}");
            }
        }
        // Zero padding: the first frame (centred on sample 0) sees half the cosine.
        let z = Stft::new(n, 4, &vec![1.0; n], true, Pad::Zeros, &dev).unwrap();
        let f = z.frames(&x);
        assert_eq!(&f[0..8], &[0.0; 8]);
        assert_eq!(f[8], x[0]);
        assert_eq!(Stft::new(n, 4, &vec![1.0; n], false, Pad::Zeros, &dev).unwrap().frame_count(15), 0);
        assert!(Stft::new(n, 4, &[1.0; 3], true, Pad::Zeros, &dev).is_err());
        assert_eq!(stft.power(&[]).unwrap().dims(), &[1, 9]);
    }
}

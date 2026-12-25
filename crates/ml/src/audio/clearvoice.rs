//! ClearVoice (ClearerVoice-Studio's MossFormer2_SE_48K "denoise" and
//! MossFormer2_SR_48K "restore"; code and checkpoints Apache-2.0) around its two networks, ported
//! from Speech Studio's Python bridge (`python/bridges/enhance.py`, removed earlier: `git show 53c55271:python/bridges/enhance.py`), the reference
//! (a later step wires this into the worker).
//!
//! The networks run as ONNX exports ([`Networks`]); everything around them is here:
//!
//! - **Denoise** (per window): 60 Kaldi log mel banks of 40 ms Hamming frames every 8 ms (2048-point
//!   FFT, DC removed, pre-emphasis 0.97, Gaussian dither of 1 at 16-bit scale as the model was
//!   trained), their regression deltas and the deltas' deltas → `[T, 180]` → the network's mask
//!   `[T, 961]` → the masked 1920-point STFT (Hamming, hop 384, no centring) back to samples.
//! - **Restore** (per window): an 80-band Slaney log mel (1024-point periodic Hann, hop 256,
//!   reflect padded, 0-8 kHz) → MossFormer2 + the HiFi-GAN-style generator → samples; then over the
//!   whole clip the input's own band is kept below its bandwidth ([`keep_input_band`]: the
//!   frequency under which 99 % of its energy lies, 4th-order Butterworth, zero phase, as scipy's
//!   `butter` / `filtfilt`), faded in over 100 ms.
//! - **Windows**: 4 s windows every 3 s, each window's outer 0.5 s dropped where a neighbour
//!   covers it, 10 ms raised-cosine cross-fades at the joins ([`windowed`]); a clip up to 4 s is
//!   one window at its own length.
//!
//! Everything is 48 kHz mono; the arithmetic is `f64` (the bridge's numpy is too; its torch parts
//! are `f32`, within the parity tests' bounds).

use rustfft::FftPlanner;
use rustfft::num_complex::Complex64;

use crate::engine::JobError;

/// The rate both networks run at.
pub const RATE: u32 = 48_000;
/// Decode window (samples).
pub const WINDOW: usize = 4 * RATE as usize;
/// Window hop (samples).
pub const HOP: usize = 3 * RATE as usize;
/// Cross-fade at window joins (10 ms).
pub const XFADE: usize = RATE as usize / 100;
/// The denoise front end reads samples at 16-bit scale.
pub const WAV_SCALE: f64 = 32768.0;

/// Denoise frame length, hop and FFT size (the banks' FFT is the length rounded up to a power of two).
pub const SE_WIN: usize = 1920;
pub const SE_SHIFT: usize = 384;
const SE_BANK_FFT: usize = 2048;
/// Log mel banks of the denoise front end; the network reads them with both deltas.
pub const SE_MELS: usize = 60;
pub const SE_FEATS: usize = 3 * SE_MELS;
/// Mask bins (the 1920-point STFT's).
pub const SE_BINS: usize = SE_WIN / 2 + 1;
/// Restore front end: FFT size, hop, mel bands, top of the mel range.
pub const SR_FFT: usize = 1024;
pub const SR_HOP: usize = 256;
pub const SR_MELS: usize = 80;
const SR_BINS: usize = SR_FFT / 2 + 1;
const SR_FMAX: f64 = 8000.0;

/// The two networks (ONNX sessions in the worker; stand-ins in tests).
pub trait Networks {
    /// Denoise: `feats` (`frames × SE_FEATS`, frame-major) → the mask (`frames × SE_BINS`).
    fn mask(&self, feats: &[f32], frames: usize) -> Result<Vec<f32>, JobError>;
    /// Restore: the log mel (`SR_MELS × frames`, band-major) → `SR_HOP · frames` samples.
    fn restore(&self, mel: &[f32], frames: usize) -> Result<Vec<f32>, JobError>;
}

/// Gaussian dither (splitmix64 + Box-Muller): any normal noise does, the bridge's is unseeded.
pub struct Dither {
    state: u64,
    spare: Option<f64>,
}

impl Dither {
    pub fn new(seed: u64) -> Dither {
        Dither { state: seed, spare: None }
    }

    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    /// A standard normal sample.
    pub fn gauss(&mut self) -> f64 {
        if let Some(s) = self.spare.take() {
            return s;
        }
        let (u, v) = (self.uniform(), self.uniform());
        let r = (-2.0 * u.ln()).sqrt();
        let a = std::f64::consts::TAU * v;
        self.spare = Some(r * a.sin());
        r * a.cos()
    }
}

/// Whole frames of `length` every `hop` in `n` samples (no padding).
fn frame_count(n: usize, length: usize, hop: usize) -> usize {
    if n >= length { 1 + (n - length) / hop } else { 0 }
}

fn kaldi_mel(f: f64) -> f64 {
    1127.0 * (1.0 + f / 700.0).ln()
}

/// Kaldi's triangular mel filters, 20 Hz to Nyquist, over `n_fft / 2 + 1` bins (the Nyquist bin
/// gets none): `n_mels × (n_fft / 2 + 1)`, band-major.
pub fn kaldi_mel_banks(n_mels: usize, n_fft: usize, rate: f64) -> Vec<f64> {
    let bins = n_fft / 2;
    let (lo, hi) = (kaldi_mel(20.0), kaldi_mel(rate / 2.0));
    let delta = (hi - lo) / (n_mels + 1) as f64;
    let mut out = vec![0.0; n_mels * (bins + 1)];
    for (m, row) in out.chunks_exact_mut(bins + 1).enumerate() {
        let left = lo + m as f64 * delta;
        let (center, right) = (left + delta, left + 2.0 * delta);
        for (k, w) in row.iter_mut().take(bins).enumerate() {
            let mel = kaldi_mel(k as f64 * rate / n_fft as f64);
            let up = (mel - left) / (center - left);
            let down = (right - mel) / (right - center);
            *w = up.min(down).max(0.0);
        }
    }
    out
}

/// The denoise front end's log banks of `x` (16-bit scale): `frames × SE_MELS` (`f32`, as the
/// bridge hands them on). `dither` adds its noise to every frame, as in training.
pub fn kaldi_fbank(x: &[f64], mut dither: Option<&mut Dither>) -> (usize, Vec<f32>) {
    let frames = frame_count(x.len(), SE_WIN, SE_SHIFT);
    let window: Vec<f64> = (0..SE_WIN).map(|n| 0.54 - 0.46 * (std::f64::consts::TAU * n as f64 / (SE_WIN - 1) as f64).cos()).collect();
    let banks = kaldi_mel_banks(SE_MELS, SE_BANK_FFT, f64::from(RATE));
    let fft = FftPlanner::<f64>::new().plan_fft_forward(SE_BANK_FFT);
    let mut out = Vec::with_capacity(frames * SE_MELS);
    let mut f = vec![0f64; SE_WIN];
    let mut buf = vec![Complex64::default(); SE_BANK_FFT];
    let mut power = vec![0f64; SE_BANK_FFT / 2 + 1];
    for t in 0..frames {
        let src = x.get(t * SE_SHIFT..t * SE_SHIFT + SE_WIN).unwrap_or_default();
        f.iter_mut().zip(src.iter().chain(std::iter::repeat(&0.0))).for_each(|(d, s)| *d = *s);
        if let Some(d) = dither.as_deref_mut() {
            f.iter_mut().for_each(|v| *v += d.gauss());
        }
        let mean = f.iter().sum::<f64>() / SE_WIN as f64;
        f.iter_mut().for_each(|v| *v -= mean);
        for i in (1..SE_WIN).rev() {
            let prev = f.get(i - 1).copied().unwrap_or(0.0);
            if let Some(v) = f.get_mut(i) {
                *v -= 0.97 * prev;
            }
        }
        if let Some(v) = f.first_mut() {
            *v -= 0.97 * *v;
        }
        buf.iter_mut().for_each(|b| *b = Complex64::default());
        for ((b, v), w) in buf.iter_mut().zip(&f).zip(&window) {
            b.re = v * w;
        }
        fft.process(&mut buf);
        for (p, b) in power.iter_mut().zip(&buf) {
            *p = b.re * b.re + b.im * b.im;
        }
        for row in banks.chunks_exact(power.len()) {
            let e: f64 = row.iter().zip(&power).map(|(w, p)| w * p).sum();
            out.push(e.max(f64::from(f32::EPSILON)).ln() as f32);
        }
    }
    (frames, out)
}

/// Regression deltas (window 2, edges repeated) of `x` (`rows × t`, row-major) along `t`.
pub fn deltas(x: &[f32], rows: usize, t: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows * t);
    for row in x.chunks_exact(t.max(1)).take(rows) {
        for i in 0..t {
            let mut acc = 0.0f64;
            for k in -2i64..=2 {
                let j = (i as i64 + k).clamp(0, t as i64 - 1) as usize;
                acc += k as f64 * f64::from(row.get(j).copied().unwrap_or(0.0));
            }
            out.push((acc / 10.0) as f32);
        }
    }
    out
}

/// The denoise network's input for `x` (16-bit scale): `frames × SE_FEATS`, each frame its 60
/// banks, their deltas, the deltas' deltas.
pub fn se_features(x: &[f64], dither: Option<&mut Dither>) -> (usize, Vec<f32>) {
    let (frames, fb) = kaldi_fbank(x, dither);
    // Band-major for the deltas (time is the last axis).
    let mut bt = vec![0f32; SE_MELS * frames];
    for (t, row) in fb.as_chunks::<SE_MELS>().0.iter().enumerate() {
        for (m, v) in row.iter().enumerate() {
            if let Some(d) = bt.get_mut(m * frames + t) {
                *d = *v;
            }
        }
    }
    let d1 = deltas(&bt, SE_MELS, frames);
    let d2 = deltas(&d1, SE_MELS, frames);
    let mut out = Vec::with_capacity(frames * SE_FEATS);
    for (t, row) in fb.as_chunks::<SE_MELS>().0.iter().enumerate() {
        out.extend_from_slice(row);
        out.extend((0..SE_MELS).map(|m| d1.get(m * frames + t).copied().unwrap_or(0.0)));
        out.extend((0..SE_MELS).map(|m| d2.get(m * frames + t).copied().unwrap_or(0.0)));
    }
    (frames, out)
}

/// `x` (16-bit scale) with its 1920-point STFT scaled bin by bin by `mask` (`frames × SE_BINS`),
/// back to `x.len()` samples (torch's `istft` without centring; past the last frame, zeros).
pub fn apply_mask(x: &[f64], mask: &[f32], frames: usize) -> Vec<f64> {
    let n = x.len();
    let frames = frames.min(frame_count(n, SE_WIN, SE_SHIFT)).min(mask.len() / SE_BINS);
    // torch's `hamming_window(periodic=False)` in f32.
    let window: Vec<f64> = (0..SE_WIN).map(|i| f64::from((0.54 - 0.46 * (std::f64::consts::TAU * i as f64 / (SE_WIN - 1) as f64).cos()) as f32)).collect();
    let mut planner = FftPlanner::<f64>::new();
    let (fwd, inv) = (planner.plan_fft_forward(SE_WIN), planner.plan_fft_inverse(SE_WIN));
    let covered = if frames == 0 { 0 } else { SE_WIN + SE_SHIFT * (frames - 1) };
    let mut y = vec![0f64; covered];
    let mut env = vec![0f64; covered];
    let mut buf = vec![Complex64::default(); SE_WIN];
    for (t, m) in mask.as_chunks::<SE_BINS>().0.iter().take(frames).enumerate() {
        let s = t * SE_SHIFT;
        let src = x.get(s..s + SE_WIN).unwrap_or_default();
        for ((b, v), w) in buf.iter_mut().zip(src.iter().chain(std::iter::repeat(&0.0))).zip(&window) {
            // The bridge hands torch f32 samples.
            *b = Complex64::new(f64::from(*v as f32) * w, 0.0);
        }
        fwd.process(&mut buf);
        for (k, g) in m.iter().enumerate() {
            if let Some(b) = buf.get_mut(k) {
                *b *= f64::from(*g);
            }
        }
        // A real inverse: DC's and Nyquist's imaginary parts drop out, the rest mirrors.
        for k in [0, SE_WIN / 2] {
            if let Some(b) = buf.get_mut(k) {
                b.im = 0.0;
            }
        }
        for k in SE_BINS..SE_WIN {
            let c = buf.get(SE_WIN - k).map_or_else(Complex64::default, |c| c.conj());
            if let Some(b) = buf.get_mut(k) {
                *b = c;
            }
        }
        inv.process(&mut buf);
        for (i, (b, w)) in buf.iter().zip(&window).enumerate() {
            if let (Some(o), Some(e)) = (y.get_mut(s + i), env.get_mut(s + i)) {
                *o += b.re / SE_WIN as f64 * w;
                *e += w * w;
            }
        }
    }
    let mut out: Vec<f64> = y.iter().zip(&env).map(|(v, e)| if *e > 1e-11 { v / e } else { 0.0 }).collect();
    out.resize(n, 0.0);
    out
}

/// One denoise window: samples (unit scale) → samples.
pub fn se_window(seg: &[f64], nets: &dyn Networks, dither: Option<&mut Dither>) -> Result<Vec<f64>, JobError> {
    let x: Vec<f64> = seg.iter().map(|v| v * WAV_SCALE).collect();
    let (frames, feats) = se_features(&x, dither);
    if frames == 0 {
        return Err(JobError::bad_request(format!("{} samples are too short to denoise", seg.len())));
    }
    let mask = nets.mask(&feats, frames)?;
    if mask.len() != frames * SE_BINS {
        return Err(JobError::internal(format!("the denoise network answered {} values for {frames} frames", mask.len())));
    }
    Ok(apply_mask(&x, &mask, frames).iter().map(|v| v / WAV_SCALE).collect())
}

/// numpy's `linspace(a, b, n)`.
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    if n < 2 {
        return vec![a; n];
    }
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + a).collect();
    if let Some(l) = v.last_mut() {
        *l = b;
    }
    v
}

/// Slaney-scale, area-normalised mel filters (librosa's default): `n_mels × (n_fft / 2 + 1)`.
pub fn slaney_mel_banks(rate: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<f64> {
    let (f_sp, min_log_hz) = (200.0 / 3.0, 1000.0);
    let (min_log_mel, logstep) = (min_log_hz / f_sp, 6.4f64.ln() / 27.0);
    let hz_to_mel = |f: f64| if f >= min_log_hz { min_log_mel + (f.max(1e-12) / min_log_hz).ln() / logstep } else { f / f_sp };
    let mel_to_hz = |m: f64| if m >= min_log_mel { min_log_hz * (logstep * (m - min_log_mel)).exp() } else { f_sp * m };
    let bins = n_fft / 2 + 1;
    let fft_freqs = linspace(0.0, rate / 2.0, bins);
    let mel_f: Vec<f64> = linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2).into_iter().map(mel_to_hz).collect();
    let fdiff: Vec<f64> = mel_f.windows(2).map(|w| w.get(1).copied().unwrap_or(0.0) - w.first().copied().unwrap_or(0.0)).collect();
    let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
    let mut out = Vec::with_capacity(n_mels * bins);
    for m in 0..n_mels {
        let enorm = 2.0 / (at(&mel_f, m + 2) - at(&mel_f, m));
        for f in &fft_freqs {
            let lower = -(at(&mel_f, m) - f) / at(&fdiff, m);
            let upper = (at(&mel_f, m + 2) - f) / at(&fdiff, m + 1);
            out.push(lower.min(upper).max(0.0) * enorm);
        }
    }
    out
}

/// `i` reflected into `0..n` (torch's `reflect` padding: the edge sample isn't repeated).
fn reflect(i: i64, n: usize) -> usize {
    if n < 2 {
        return 0;
    }
    let period = 2 * (n as i64 - 1);
    let r = i.rem_euclid(period);
    (if r >= n as i64 { period - r } else { r }) as usize
}

/// The restore network's input for `x` (unit scale): `SR_MELS × frames` log mel energies.
pub fn sr_mel(x: &[f32]) -> (usize, Vec<f32>) {
    let n = x.len();
    let pad = (SR_FFT - SR_HOP) / 2;
    let len = n + 2 * pad;
    let frames = frame_count(len, SR_FFT, SR_HOP);
    let padded: Vec<f64> = (0..len).map(|i| f64::from(x.get(reflect(i as i64 - pad as i64, n)).copied().unwrap_or(0.0))).collect();
    let window: Vec<f64> = (0..SR_FFT).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / SR_FFT as f64).cos()).collect();
    let banks: Vec<f64> = slaney_mel_banks(f64::from(RATE), SR_FFT, SR_MELS, 0.0, SR_FMAX).into_iter().map(|v| f64::from(v as f32)).collect();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(SR_FFT);
    let mut mel = vec![0f32; SR_MELS * frames];
    let mut buf = vec![Complex64::default(); SR_FFT];
    let mut mag = vec![0f64; SR_BINS];
    for t in 0..frames {
        let src = padded.get(t * SR_HOP..t * SR_HOP + SR_FFT).unwrap_or_default();
        for ((b, v), w) in buf.iter_mut().zip(src.iter().chain(std::iter::repeat(&0.0))).zip(&window) {
            *b = Complex64::new(v * w, 0.0);
        }
        fft.process(&mut buf);
        for (m, b) in mag.iter_mut().zip(&buf) {
            *m = (b.re * b.re + b.im * b.im + 1e-9).sqrt();
        }
        for (b, row) in banks.as_chunks::<SR_BINS>().0.iter().enumerate() {
            let e: f64 = row.iter().zip(&mag).map(|(w, m)| w * m).sum();
            if let Some(o) = mel.get_mut(b * frames + t) {
                *o = e.max(1e-5).ln() as f32;
            }
        }
    }
    (frames, mel)
}

/// One restore window: samples → as many samples (the generator's, start aligned, zero padded).
pub fn sr_window(seg: &[f64], nets: &dyn Networks) -> Result<Vec<f64>, JobError> {
    let x: Vec<f32> = seg.iter().map(|v| *v as f32).collect();
    let (frames, mel) = sr_mel(&x);
    if frames == 0 {
        return Err(JobError::bad_request(format!("{} samples are too short to restore", seg.len())));
    }
    let y = nets.restore(&mel, frames)?;
    let mut out: Vec<f64> = y.iter().take(seg.len()).map(|v| f64::from(*v)).collect();
    out.resize(seg.len(), 0.0);
    Ok(out)
}

/// Start of each window covering `n` samples, and the padded length.
pub fn window_starts(n: usize) -> (Vec<usize>, usize) {
    if n <= WINDOW {
        return (vec![0], WINDOW);
    }
    let k = (n - WINDOW).div_ceil(HOP);
    ((0..=k).map(|i| i * HOP).collect(), WINDOW + k * HOP)
}

/// `run` (a window → as many samples) over [`WINDOW`]s every [`HOP`]: each window's outer
/// `(WINDOW − HOP) / 2` dropped where a neighbour covers it (the clip's ends are kept),
/// neighbours cross-faded over [`XFADE`] samples around each join.
pub fn windowed(x: &[f64], run: &mut dyn FnMut(&[f64]) -> Result<Vec<f64>, JobError>) -> Result<Vec<f64>, JobError> {
    let n = x.len();
    if n <= WINDOW {
        let mut y = run(x)?;
        y.resize(n, 0.0);
        return Ok(y);
    }
    let (starts, total) = window_starts(n);
    let mut padded = x.to_vec();
    padded.resize(total, 0.0);
    let mut out = vec![0f64; total];
    let give = (WINDOW - HOP) / 2;
    let half = XFADE / 2;
    let up: Vec<f64> = (0..XFADE).map(|i| 0.5 - 0.5 * (std::f64::consts::PI * (i as f64 + 0.5) / XFADE as f64).cos()).collect();
    let mut w = vec![0f64; WINDOW];
    for (i, s) in starts.iter().enumerate() {
        let y = run(padded.get(*s..s + WINDOW).unwrap_or_default())?;
        let last = i + 1 == starts.len();
        let a = if i == 0 { 0 } else { give - half };
        let b = if last { WINDOW } else { WINDOW - give + half };
        w.iter_mut().enumerate().for_each(|(j, v)| *v = if (a..b).contains(&j) { 1.0 } else { 0.0 });
        if i > 0 {
            w.iter_mut().skip(a).zip(&up).for_each(|(v, u)| *v = *u);
        }
        if !last {
            w.iter_mut().skip(b - XFADE).zip(&up).for_each(|(v, u)| *v = 1.0 - u);
        }
        for ((o, g), v) in out.iter_mut().skip(*s).zip(&w).zip(&y) {
            *o += g * v;
        }
    }
    out.truncate(n);
    Ok(out)
}

/// scipy's `stft(x, fs=RATE)` energy per frequency, summed over time: the frequency under which
/// 99 % of `x`'s energy lies (None for a silent or invalid signal).
fn bandwidth(x: &[f64]) -> Option<f64> {
    const SEG: usize = 256;
    const STEP: usize = 128;
    let mut p = vec![0f64; SEG / 2];
    p.extend_from_slice(x);
    p.resize(p.len() + SEG / 2, 0.0);
    let r = (p.len() - SEG) % STEP;
    p.resize(p.len() + if r == 0 { 0 } else { STEP - r }, 0.0);
    let win: Vec<f64> = (0..SEG).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / SEG as f64).cos()).collect();
    let scale = 1.0 / win.iter().sum::<f64>();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(SEG);
    let mut per_f = vec![0f64; SEG / 2 + 1];
    let mut buf = vec![Complex64::default(); SEG];
    for t in 0..frame_count(p.len(), SEG, STEP) {
        let src = p.get(t * STEP..t * STEP + SEG).unwrap_or_default();
        for ((b, v), w) in buf.iter_mut().zip(src).zip(&win) {
            *b = Complex64::new(v * w, 0.0);
        }
        fft.process(&mut buf);
        for (e, b) in per_f.iter_mut().zip(&buf) {
            *e += (b * scale).norm_sqr();
        }
    }
    let total: f64 = per_f.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return None;
    }
    let mut cum = 0.0;
    let k = per_f.iter().position(|e| {
        cum += e;
        cum / total >= 0.99
    })?;
    Some(k as f64 / (SEG as f64 * (1.0 / f64::from(RATE))))
}

/// numpy's `poly`: the real coefficients of `Π (x − r)`.
fn poly(roots: &[Complex64]) -> Vec<f64> {
    let mut a = vec![Complex64::new(1.0, 0.0)];
    for r in roots {
        let mut next = vec![Complex64::default(); a.len() + 1];
        for (i, c) in a.iter().enumerate() {
            if let Some(n) = next.get_mut(i) {
                *n += c;
            }
            if let Some(n) = next.get_mut(i + 1) {
                *n -= c * r;
            }
        }
        a = next;
    }
    a.iter().map(|c| c.re).collect()
}

/// scipy's `butter(4, wn, low / high)` (`wn` of Nyquist) as `(b, a)`.
pub fn butter4(wn: f64, high: bool) -> (Vec<f64>, Vec<f64>) {
    const N: i32 = 4;
    let fs2 = 4.0;
    let warped = 4.0 * (std::f64::consts::PI * wn / 2.0).tan();
    let proto: Vec<Complex64> = (0..N).map(|i| -(Complex64::new(0.0, std::f64::consts::PI * f64::from(2 * i - N + 1) / f64::from(2 * N))).exp()).collect();
    let (z, p, k): (Vec<Complex64>, Vec<Complex64>, f64) = if high {
        let p: Vec<Complex64> = proto.iter().map(|p| warped / p).collect();
        let prod = proto.iter().fold(Complex64::new(1.0, 0.0), |acc, p| acc * -p);
        (vec![Complex64::default(); N as usize], p, (Complex64::new(1.0, 0.0) / prod).re)
    } else {
        (vec![], proto.iter().map(|p| p * warped).collect(), warped.powi(N))
    };
    let zz: Vec<Complex64> = z.iter().map(|z| (fs2 + z) / (fs2 - z)).chain(std::iter::repeat_n(Complex64::new(-1.0, 0.0), p.len() - z.len())).collect();
    let pz: Vec<Complex64> = p.iter().map(|p| (fs2 + p) / (fs2 - p)).collect();
    let num = z.iter().fold(Complex64::new(1.0, 0.0), |acc, z| acc * (fs2 - z));
    let den = p.iter().fold(Complex64::new(1.0, 0.0), |acc, p| acc * (fs2 - p));
    let kz = k * (num / den).re;
    (poly(&zz).into_iter().map(|c| c * kz).collect(), poly(&pz))
}

/// `a x = b` for a small dense system (Gaussian elimination, partial pivoting).
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for c in 0..n {
        let piv = (c..n).max_by(|i, j| {
            let v = |r: usize| a.get(r).and_then(|row| row.get(c)).map_or(0.0, |v| v.abs());
            v(*i).total_cmp(&v(*j))
        });
        if let Some(pv) = piv {
            a.swap(c, pv);
            b.swap(c, pv);
        }
        let Some(pivot_row) = a.get(c).cloned() else { break };
        let d = pivot_row.get(c).copied().unwrap_or(0.0);
        if d == 0.0 {
            continue;
        }
        let bc = b.get(c).copied().unwrap_or(0.0);
        for r in c + 1..n {
            let Some(row) = a.get_mut(r) else { continue };
            let f = row.get(c).copied().unwrap_or(0.0) / d;
            for (x, y) in row.iter_mut().zip(&pivot_row).skip(c) {
                *x -= f * y;
            }
            if let Some(v) = b.get_mut(r) {
                *v -= f * bc;
            }
        }
    }
    let mut x = vec![0f64; n];
    for r in (0..n).rev() {
        let row = a.get(r).cloned().unwrap_or_default();
        let s: f64 = (r + 1..n).map(|j| row.get(j).copied().unwrap_or(0.0) * x.get(j).copied().unwrap_or(0.0)).sum();
        let d = row.get(r).copied().unwrap_or(0.0);
        if let Some(v) = x.get_mut(r) {
            *v = if d == 0.0 { 0.0 } else { (b.get(r).copied().unwrap_or(0.0) - s) / d };
        }
    }
    x
}

/// scipy's `lfilter_zi(b, a)` (`a[0] = 1`).
fn lfilter_zi(b: &[f64], a: &[f64]) -> Vec<f64> {
    // The state's length saturates: an empty filter has none (`len − 1`
    // wrapped to `usize::MAX` rows).
    let n = a.len().max(b.len()).saturating_sub(1);
    let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
    // I − companion(a)ᵀ: the companion's first row is −a[1..], its subdiagonal ones.
    let m: Vec<Vec<f64>> = (0..n)
        .map(|r| {
            (0..n)
                .map(|c| {
                    let comp_t = if c == 0 {
                        -at(a, r + 1)
                    } else if r == c - 1 {
                        1.0
                    } else {
                        0.0
                    };
                    f64::from(u8::from(r == c)) - comp_t
                })
                .collect()
        })
        .collect();
    let rhs: Vec<f64> = (1..=n).map(|i| at(b, i) - at(a, i) * at(b, 0)).collect();
    solve(m, rhs)
}

/// scipy's `lfilter(b, a, x, zi)` (direct form II transposed, `a[0] = 1`).
pub(crate) fn lfilter(b: &[f64], a: &[f64], x: &[f64], mut z: Vec<f64>) -> Vec<f64> {
    let k = z.len();
    let at = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
    x.iter()
        .map(|&xn| {
            let y = z.first().copied().unwrap_or(0.0) + at(b, 0) * xn;
            for i in 0..k {
                let next = if i + 1 < k { z.get(i + 1).copied().unwrap_or(0.0) } else { 0.0 };
                if let Some(zi) = z.get_mut(i) {
                    *zi = next + xn * at(b, i + 1) - y * at(a, i + 1);
                }
            }
            y
        })
        .collect()
}

/// scipy's `filtfilt(b, a, x)` (odd extension of `3 · max(len(a), len(b))` samples, steady-state
/// initial conditions); `x` must be longer than that.
pub fn filtfilt(b: &[f64], a: &[f64], x: &[f64]) -> Vec<f64> {
    let edge = 3 * a.len().max(b.len());
    let n = x.len();
    if n <= edge {
        return x.to_vec();
    }
    let (first, last) = (x.first().copied().unwrap_or(0.0), x.last().copied().unwrap_or(0.0));
    let at = |i: usize| x.get(i).copied().unwrap_or(0.0);
    let mut ext: Vec<f64> = (1..=edge).rev().map(|i| 2.0 * first - at(i)).collect();
    ext.extend_from_slice(x);
    ext.extend((2..edge + 2).map(|i| 2.0 * last - at(n - i)));
    let zi = lfilter_zi(b, a);
    let x0 = ext.first().copied().unwrap_or(0.0);
    let mut y = lfilter(b, a, &ext, zi.iter().map(|z| z * x0).collect());
    let y0 = y.last().copied().unwrap_or(0.0);
    y.reverse();
    let mut y = lfilter(b, a, &y, zi.iter().map(|z| z * y0).collect());
    y.reverse();
    y.get(edge..edge + n).map(<[f64]>::to_vec).unwrap_or_default()
}

/// MossFormer2_SR_48K's band substitution: below `low`'s bandwidth `low` itself, above it
/// `high` (the restored signal), faded in over the first 100 ms.
pub fn keep_input_band(low: &[f64], high: &[f64]) -> Vec<f64> {
    let m = low.len().min(high.len());
    let (low, high) = (low.get(..m).unwrap_or_default(), high.get(..m).unwrap_or_default());
    if m < 64 {
        return high.to_vec();
    }
    let Some(cutoff) = bandwidth(low) else { return high.to_vec() };
    let nyquist = f64::from(RATE) / 2.0;
    let wn = cutoff.max(100.0).min(0.95 * nyquist) / nyquist;
    let (b, a) = butter4(wn, false);
    let kept = filtfilt(&b, &a, low);
    let (b, a) = butter4(wn, true);
    let fade = linspace(0.0, 1.0, RATE as usize / 10);
    filtfilt(&b, &a, high)
        .iter()
        .zip(&kept)
        .zip(low)
        .enumerate()
        .map(|(i, ((h, k), l))| {
            let r = fade.get(i).copied().unwrap_or(1.0);
            (1.0 - r) * l + r * (h + k)
        })
        .collect()
}

/// The chain on 48 kHz mono `x`: denoise, then restore (either may be off). `dither` seeds the
/// denoise front end's training dither (None: no dither, the parity tests'). `progress(fraction)`
/// before each window; an error from it stops.
pub fn enhance(
    x: &[f32],
    nets: &dyn Networks,
    denoise: bool,
    restore: bool,
    dither: Option<u64>,
    progress: &mut dyn FnMut(f64) -> Result<(), JobError>,
) -> Result<Vec<f32>, JobError> {
    let mut x: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
    let stages = usize::from(denoise) + usize::from(restore);
    let windows = window_starts(x.len()).0.len().max(1);
    let mut done = 0usize;
    let mut tick = |progress: &mut dyn FnMut(f64) -> Result<(), JobError>| {
        let f = done as f64 / (windows * stages.max(1)) as f64;
        done += 1;
        progress(f)
    };
    if denoise {
        let mut d = dither.map(Dither::new);
        x = windowed(&x, &mut |seg| {
            tick(progress)?;
            se_window(seg, nets, d.as_mut())
        })?;
    }
    if restore {
        let restored = windowed(&x, &mut |seg| {
            tick(progress)?;
            sr_window(seg, nets)
        })?;
        x = keep_input_band(&x, &restored);
    }
    progress(1.0)?;
    Ok(x.iter().map(|v| *v as f32).collect())
}

#[cfg(test)]
#[path = "clearvoice_tests.rs"]
mod tests;

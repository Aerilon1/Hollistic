//! The band-limited audio resampler, shared by the ML worker (`effectcraft-ml`:
//! every speech model reads 16 kHz), Auto Captions' host side (`effectcraft-captions`, the
//! engine) and, later, the audio effects. Layer 0, std only.
//!
//! [`resample`] converts a whole signal; [`Resampler`] does the same in pieces: the concatenated
//! output of its [`push`](Resampler::push) calls and [`finish`](Resampler::finish) equals
//! [`resample`] of the whole signal, so a long file can be read in blocks without a click at
//! every join (it keeps the filter's reach of input and the exact output phase between calls).
//!
//! The filter: Kaiser-windowed sinc, ~85 dB stop band, pass band to 94.5 % of the lower Nyquist
//! frequency; output sample `j` sits at input time `j · from / to` exactly (rational phase, no
//! drift). The signal is taken as zero outside what was given.

/// Kaiser-windowed sinc resampler: zero crossings each side of the centre.
const ZEROS: f64 = 24.0;
/// Kaiser β (about 85 dB stop-band attenuation).
const BETA: f64 = 8.6;
/// Pass band edge as a fraction of the lower Nyquist frequency.
const ROLLOFF: f64 = 0.945;
/// Phases precomputed up to this many (the reduced output rate); above, taps are computed per
/// sample.
const MAX_TABLE_PHASES: u64 = 2048;

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// Zeroth-order modified Bessel function of the first kind (Kaiser window).
fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0, 1.0, x * x / 4.0);
    for k in 1..64 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// The filter's cut-off relative to the input rate (the kernel widens when downsampling).
fn cutoff(from: u32, to: u32) -> f64 {
    ROLLOFF * (f64::from(to) / f64::from(from.max(1))).min(1.0)
}

/// Input samples the filter reaches on each side of an output sample.
fn filter_half(from: u32, to: u32) -> usize {
    (ZEROS / cutoff(from, to)).ceil() as usize
}

/// `(up, down)` of `from` Hz → `to` Hz in lowest terms: output sample `j` sits at input
/// position `j · down / up`. `(1, 1)` when either rate is 0.
pub fn ratio(from: u32, to: u32) -> (u64, u64) {
    if from == 0 || to == 0 {
        return (1, 1);
    }
    let g = gcd(u64::from(from), u64::from(to));
    (u64::from(to) / g, u64::from(from) / g)
}

/// Input samples the filter reaches on each side of an output sample (`from` Hz → `to` Hz).
pub fn reach(from: u32, to: u32) -> usize {
    filter_half(from, to)
}

/// The polyphase filter of one rate pair.
struct Filter {
    up: u64,
    down: u64,
    half: i64,
    taps: usize,
    cutoff: f64,
    /// Phase `p`'s taps at `p · taps .. (p + 1) · taps` (when there are at most
    /// [`MAX_TABLE_PHASES`] phases).
    table: Option<Vec<f32>>,
}

impl Filter {
    fn new(from: u32, to: u32) -> Filter {
        let (up, down) = ratio(from, to);
        let half = filter_half(from, to) as i64;
        let mut f = Filter { up, down, half, taps: (2 * half) as usize, cutoff: cutoff(from, to), table: None };
        // Polyphase table: for phase p (= (j·down) mod up), taps k = 0..taps at input offsets
        // base - half + 1 + k where base = floor(j·down/up).
        if up <= MAX_TABLE_PHASES {
            let mut t = Vec::with_capacity(up as usize * f.taps);
            for p in 0..up {
                let frac = p as f64 / up as f64;
                for k in 0..f.taps {
                    let off = k as i64 - half + 1;
                    t.push(f.kernel(off as f64 - frac) as f32);
                }
            }
            f.table = Some(t);
        }
        f
    }

    /// The kernel at `t` input samples from the centre.
    fn kernel(&self, t: f64) -> f64 {
        let a = t.abs();
        let half = self.half as f64;
        if a >= half {
            return 0.0;
        }
        let w = bessel_i0(BETA * (1.0 - (a / half).powi(2)).max(0.0).sqrt()) / bessel_i0(BETA);
        let s = if a < 1e-12 { 1.0 } else { (std::f64::consts::PI * self.cutoff * t).sin() / (std::f64::consts::PI * self.cutoff * t) };
        self.cutoff * s * w
    }

    /// The input position of output sample `j`: (`floor(j · down / up)`, phase).
    fn at(&self, j: u64) -> (i64, usize) {
        let pos = j * self.down;
        ((pos / self.up) as i64, (pos % self.up) as usize)
    }

    /// Output sample `j` from `x`, whose first sample is input sample `offset`; input outside
    /// `x` counts as zero. `scratch` holds `taps` values (used when there is no table).
    fn sample(&self, j: u64, x: &[f32], offset: i64, scratch: &mut [f32]) -> f32 {
        let (base, p) = self.at(j);
        let taps = self.taps;
        let row: &[f32] = match &self.table {
            Some(t) => t.get(p * taps..(p + 1) * taps).unwrap_or_default(),
            None => {
                let frac = p as f64 / self.up as f64;
                for (k, s) in scratch.iter_mut().enumerate() {
                    *s = self.kernel((k as i64 - self.half + 1) as f64 - frac) as f32;
                }
                scratch
            }
        };
        // Taps over input samples first .. first + taps, clipped to what is there.
        let first = base - self.half + 1;
        let (lo, hi) = (first.max(offset), (first + taps as i64).min(offset + x.len() as i64));
        let acc: f64 = if lo < hi {
            let xs = x.get((lo - offset) as usize..(hi - offset) as usize).unwrap_or_default();
            let ws = row.get((lo - first) as usize..(hi - first) as usize).unwrap_or_default();
            xs.iter().zip(ws).map(|(s, w)| f64::from(*s) * f64::from(*w)).sum()
        } else {
            0.0
        };
        acc as f32
    }
}

/// `x` at `from` Hz → `to` Hz, band-limited (Kaiser-windowed sinc, ~85 dB stop band, pass band to
/// 94.5 % of the lower Nyquist). Output length `ceil(len · to / from)`; sample `j` sits at input
/// time `j · from / to` exactly (rational phase, no drift). The signal is taken as zero outside
/// `x`.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || x.is_empty() {
        return x.to_vec();
    }
    let f = Filter::new(from, to);
    let n_out = (x.len() as u64 * f.up).div_ceil(f.down);
    let mut scratch = vec![0f32; f.taps];
    (0..n_out).map(|j| f.sample(j, x, 0, &mut scratch)).collect()
}

/// [`resample`] in pieces: [`push`](Self::push) blocks of input as they come, then
/// [`finish`](Self::finish) at the end of the signal. Everything returned, in order, is
/// `resample(whole input, from, to)`. Only the filter's reach of input is kept between calls.
pub struct Resampler {
    /// `None`: the rates are equal (or one is 0) and samples pass through.
    filter: Option<Filter>,
    /// Input from sample `start` on.
    buf: Vec<f32>,
    start: i64,
    /// Input samples pushed so far.
    pushed: u64,
    /// The next output sample.
    next: u64,
    scratch: Vec<f32>,
}

impl Resampler {
    /// A resampler from `from` Hz to `to` Hz.
    pub fn new(from: u32, to: u32) -> Resampler {
        let filter = (from != to && from != 0 && to != 0).then(|| Filter::new(from, to));
        let scratch = vec![0f32; filter.as_ref().map_or(0, |f| f.taps)];
        Resampler { filter, buf: Vec::new(), start: 0, pushed: 0, next: 0, scratch }
    }

    /// The output samples `x` completes (those whose filter reach the input now covers).
    pub fn push(&mut self, x: &[f32]) -> Vec<f32> {
        let Some(f) = &self.filter else { return x.to_vec() };
        self.buf.extend_from_slice(x);
        self.pushed += x.len() as u64;
        let mut out = Vec::new();
        loop {
            let (base, _) = f.at(self.next);
            // The last tap is at base + half.
            if base + f.half >= self.pushed as i64 {
                break;
            }
            out.push(f.sample(self.next, &self.buf, self.start, &mut self.scratch));
            self.next += 1;
        }
        // Keep the input the next output sample's first tap reaches.
        let (base, _) = f.at(self.next);
        let keep = (base - f.half + 1).max(0);
        if keep > self.start {
            let n = ((keep - self.start) as usize).min(self.buf.len());
            self.buf.drain(..n);
            self.start += n as i64;
        }
        out
    }

    /// The rest of the output (the input past the end counts as zero), up to
    /// `ceil(input length · to / from)` samples in all. The resampler then starts afresh.
    pub fn finish(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        if let Some(f) = &self.filter {
            let total = (self.pushed * f.up).div_ceil(f.down);
            while self.next < total {
                out.push(f.sample(self.next, &self.buf, self.start, &mut self.scratch));
                self.next += 1;
            }
        }
        self.buf.clear();
        self.start = 0;
        self.pushed = 0;
        self.next = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

    use super::*;

    const RATE: u32 = 16_000;

    fn sine(rate: u32, hz: f64, n: usize) -> Vec<f32> {
        (0..n).map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / f64::from(rate)).sin() as f32 * 0.5).collect()
    }

    /// A deterministic stand-in for random numbers (no dependency).
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            self.0 >> 33
        }
    }

    /// Moved from `effectcraft-ml`'s `audio/tests.rs`.
    #[test]
    fn resampling_keeps_the_pass_band_and_removes_aliases() {
        for from in [8000, 11_025, 22_050, 24_000, 32_000, 44_100, 48_000, 96_000] {
            let n = from as usize; // one second
            let y = resample(&sine(from, 1000.0, n), from, RATE);
            assert_eq!(y.len(), 16_000, "{from}");
            let want = sine(RATE, 1000.0, 16_000);
            // Away from the edges (where the signal starts and stops) the tone is exact.
            let err = y[800..15_200].iter().zip(&want[800..15_200]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(err < 2e-4, "{from} Hz: max error {err}");
            if from > RATE {
                // A tone above the new Nyquist frequency would alias to an audible one: it's gone.
                let hz = 0.5 * f64::from(RATE) + 0.25 * (0.5 * f64::from(from) - 0.5 * f64::from(RATE)) + 400.0;
                let y = resample(&sine(from, hz, n), from, RATE);
                let rms = (y[800..15_200].iter().map(|s| s * s).sum::<f32>() / 14_400.0).sqrt();
                assert!(rms < 1e-3, "{from} Hz: {hz} Hz tone leaks at rms {rms}");
            }
        }
        assert_eq!(resample(&[1.0, 2.0], 16_000, 16_000), vec![1.0, 2.0]);
        assert!(resample(&[], 48_000, 16_000).is_empty());
        // Lengths round up: 3 samples at 48 kHz → 1, 4 → 2.
        assert_eq!(resample(&[0.0; 3], 48_000, 16_000).len(), 1);
        assert_eq!(resample(&[0.0; 4], 48_000, 16_000).len(), 2);
    }

    /// Pushed in blocks of any size (1 … 48 000 samples), the output is the one-shot output.
    #[test]
    fn streaming_equals_one_shot() {
        let mut rng = Lcg(0x0770);
        // 44.1 kHz → 16 kHz has 160 phases; 22.05 kHz → 48 kHz upsamples; 96 kHz → 44.1 kHz has
        // 147 phases over a wide kernel.
        for (from, to) in [(48_000u32, RATE), (44_100, RATE), (22_050, 48_000), (96_000, 44_100)] {
            let n = 3 * from as usize + 1234;
            let x: Vec<f32> = (0..n).map(|i| ((i * 7919) % 1000) as f32 / 1000.0 - 0.5 + 0.3 * (i as f32 * 0.013).sin()).collect();
            let whole = resample(&x, from, to);
            let mut r = Resampler::new(from, to);
            let mut got = Vec::new();
            let mut at = 0;
            while at < n {
                let len = (1 + rng.next() as usize % 48_000).min(n - at);
                got.extend(r.push(&x[at..at + len]));
                at += len;
            }
            got.extend(r.finish());
            assert_eq!(got.len(), whole.len(), "{from} → {to}");
            let diff = got.iter().zip(&whole).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(diff <= 1e-6, "{from} → {to}: {diff}");
            // It starts afresh after `finish`.
            let again: Vec<f32> = r.push(&x[..1000]).into_iter().chain(r.finish()).collect();
            assert_eq!(again, resample(&x[..1000], from, to));
        }
        // Equal rates pass through; nothing in, nothing out.
        let mut r = Resampler::new(RATE, RATE);
        assert_eq!(r.push(&[1.0, 2.0]), vec![1.0, 2.0]);
        assert!(r.finish().is_empty());
        assert!(Resampler::new(48_000, RATE).finish().is_empty());
    }

    /// A tone read in 1 s blocks has no step at the joins larger than the tone's own steps (the
    /// old per-second resampling saw zeros past each block's edges and clicked there).
    #[test]
    fn no_edge_clicks() {
        let from = 48_000u32;
        let x = sine(from, 1000.0, 5 * from as usize);
        let mut r = Resampler::new(from, RATE);
        let mut y = Vec::new();
        for block in x.chunks(from as usize) {
            y.extend(r.push(block));
        }
        y.extend(r.finish());
        assert_eq!(y.len(), 5 * RATE as usize);
        // A 0.5 amplitude 1 kHz tone at 16 kHz moves at most 2 · 0.5 · sin(π · 1000 / 16000).
        let max_step = (2.0 * 0.5 * (std::f64::consts::PI * 1000.0 / f64::from(RATE)).sin()) as f32;
        // Away from where the signal itself starts and stops.
        for i in 100..y.len() - 100 {
            let step = (y[i + 1] - y[i]).abs();
            assert!(step <= max_step * 1.001 + 1e-5, "sample {i}: step {step} > {max_step}");
        }
        assert_eq!(ratio(48_000, RATE), (1, 3));
        assert_eq!(ratio(44_100, RATE), (160, 441));
        assert!(reach(48_000, RATE) > reach(RATE, 48_000));
    }
}

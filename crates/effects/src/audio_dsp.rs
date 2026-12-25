//! DSP building blocks for the rack audio effects ([`crate::audio_rack`]): a
//! trapezoidal (topology-preserving) state-variable filter that stays stable while its
//! coefficients change every few samples, a trapezoidal one-pole, Butterworth cascades for
//! 6 … 48 dB/oct slopes, parameter ramps and the pre-roll a filter needs to settle.
//!
//! The SVF is the textbook trapezoidal-integrator form (Zavalishin, "The Art of VA Filter
//! Design"; the same equations as the public "linear trapezoidal SVF" notes). Its responses are
//! the bilinear transforms (prewarped at the cut-off) of the analogue prototypes the RBJ "Audio EQ
//! Cookbook" uses, so the magnitudes equal the cookbook biquads'. Unlike a direct-form biquad its
//! state is the integrators' charge, which doesn't jump when the coefficients do: modulating the
//! cut-off neither clicks nor blows up. Every state value is flushed to zero below 1e-30 after
//! each sample (no denormal tails).

use std::f64::consts::PI;

use crate::loudness::flush;

/// Seconds a resonance at `f0` Hz with quality `q` needs to decay by 120 dB: the envelope of a
/// second-order section falls with time constant τ = 2q / (2π f0), and 120 dB is ln(10⁶) ≈ 13.8 τ.
/// (A 20 Hz 48 dB/oct Butterworth's sharpest stage needs about 0.56 s, a 50 Hz notch at Q 30
/// about 2.6 s.)
pub fn settle_seconds(f0: f64, q: f64) -> f64 {
    let f0 = f0.max(1.0);
    let q = q.max(0.0);
    13.8 * 2.0 * q / (2.0 * PI * f0)
}

/// The longest pre-roll a rack effect asks for (seconds).
pub const MAX_PREROLL: f64 = 10.0;

/// How a parameter is interpolated between two automation steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RampKind {
    /// Straight line in the parameter's own unit (dB gains, Q, percentages).
    Linear,
    /// Straight line in log2 of the value (frequencies): equal musical intervals per sample.
    Log,
}

/// A parameter moving from `from` to `to` over one automation segment. Every rack effect
/// interpolates its parameters (not its filter coefficients) with this, so they all move the same.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ramp {
    pub from: f64,
    pub to: f64,
    pub kind: RampKind,
}

impl Ramp {
    pub fn linear(from: f64, to: f64) -> Ramp {
        Ramp { from, to, kind: RampKind::Linear }
    }
    pub fn log(from: f64, to: f64) -> Ramp {
        Ramp { from, to, kind: RampKind::Log }
    }
    /// The value at fraction `x` (0 = `from`, 1 = `to`) of the segment.
    pub fn at(&self, x: f64) -> f64 {
        let x = if x.is_finite() { x.clamp(0.0, 1.0) } else { 0.0 };
        if self.from == self.to || x == 0.0 {
            return self.from;
        }
        if x == 1.0 {
            return self.to;
        }
        match self.kind {
            RampKind::Linear => self.from + (self.to - self.from) * x,
            RampKind::Log => {
                // Log of a non-positive value is undefined: fall back to the straight line.
                if self.from <= 0.0 || self.to <= 0.0 {
                    return self.from + (self.to - self.from) * x;
                }
                let (a, b) = (self.from.log2(), self.to.log2());
                (a + (b - a) * x).exp2()
            }
        }
    }
}

/// Which response a [`Svf`] produces.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SvfMode {
    LowPass,
    HighPass,
    /// Band-pass with 0 dB at the centre (the cookbook's "constant 0 dB peak gain" BPF).
    BandPass,
    Notch,
    /// Peaking (bell) EQ, gain in dB.
    Bell(f64),
    LowShelf(f64),
    HighShelf(f64),
}

/// A trapezoidal state-variable filter (one channel, f64 state).
#[derive(Clone, Copy, Debug, Default)]
pub struct Svf {
    ic1: f64,
    ic2: f64,
    a1: f64,
    a2: f64,
    a3: f64,
    m0: f64,
    m1: f64,
    m2: f64,
    // The prototype's g and k, for [`Svf::magnitude`].
    g: f64,
    k: f64,
}

/// The highest cut-off as a fraction of the sample rate (`tan` grows without bound at Nyquist).
const MAX_F_RATIO: f64 = 0.49;

impl Svf {
    /// A filter with `mode` at `f0` Hz, quality `q`, for sample rate `sr` (cleared state).
    pub fn new(mode: SvfMode, sr: f64, f0: f64, q: f64) -> Svf {
        let mut s = Svf::default();
        s.set(mode, sr, f0, q);
        s
    }

    /// Change the response, keeping the state (safe to call every sample).
    pub fn set(&mut self, mode: SvfMode, sr: f64, f0: f64, q: f64) {
        let sr = if sr.is_finite() && sr > 0.0 { sr } else { 48_000.0 };
        let f0 = if f0.is_finite() { f0.clamp(1.0, sr * MAX_F_RATIO) } else { 1000.0 };
        let q = if q.is_finite() { q.max(1e-3) } else { std::f64::consts::FRAC_1_SQRT_2 };
        let w = (PI * f0 / sr).tan();
        let k = 1.0 / q;
        let amp = |db: f64| 10f64.powf(if db.is_finite() { db } else { 0.0 } / 40.0);
        let (g, k, m) = match mode {
            SvfMode::LowPass => (w, k, [0.0, 0.0, 1.0]),
            SvfMode::HighPass => (w, k, [1.0, -k, -1.0]),
            SvfMode::BandPass => (w, k, [0.0, k, 0.0]),
            SvfMode::Notch => (w, k, [1.0, -k, 0.0]),
            SvfMode::Bell(db) => {
                let a = amp(db);
                let k = 1.0 / (q * a);
                (w, k, [1.0, k * (a * a - 1.0), 0.0])
            }
            SvfMode::LowShelf(db) => {
                let a = amp(db);
                (w / a.sqrt(), k, [1.0, k * (a - 1.0), a * a - 1.0])
            }
            SvfMode::HighShelf(db) => {
                let a = amp(db);
                (w * a.sqrt(), k, [a * a, k * (1.0 - a) * a, 1.0 - a * a])
            }
        };
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        [self.m0, self.m1, self.m2] = m;
        self.g = g;
        self.k = k;
    }

    /// The exact magnitude (linear) of the current coefficients at `f` Hz for sample
    /// rate `sr`: the analogue prototype `m0 + (m1·s + m2) / (s² + k·s + 1)` at the bilinear
    /// frequency `s = j·tan(π f / sr) / g`, which is what the trapezoidal filter computes.
    pub fn magnitude(&self, f: f64, sr: f64) -> f64 {
        if self.g <= 0.0 || sr.is_nan() || sr <= 0.0 {
            return 1.0;
        }
        let t = bilinear_tan(f, sr) / self.g;
        let (dr, di) = (1.0 - t * t, self.k * t);
        let (nr, ni) = (self.m0 * dr + self.m2, self.m0 * di + self.m1 * t);
        let d = dr * dr + di * di;
        if d > 0.0 { ((nr * nr + ni * ni) / d).sqrt() } else { 1.0 }
    }

    /// One sample through the filter.
    #[inline]
    pub fn tick(&mut self, v0: f64) -> f64 {
        let v0 = if v0.is_finite() { v0 } else { 0.0 };
        let v3 = v0 - self.ic2;
        let v1 = self.a1 * self.ic1 + self.a2 * v3;
        let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
        self.ic1 = flush(2.0 * v1 - self.ic1);
        self.ic2 = flush(2.0 * v2 - self.ic2);
        self.m0 * v0 + self.m1 * v1 + self.m2 * v2
    }

    /// Clear the state.
    pub fn reset(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }

    /// The two integrator states (exactly 0.0 once the filter has fallen silent).
    pub fn state(&self) -> [f64; 2] {
        [self.ic1, self.ic2]
    }
}

/// `tan(π f / sr)` with `f` kept just below Nyquist (where it grows without bound).
fn bilinear_tan(f: f64, sr: f64) -> f64 {
    let f = if f.is_finite() { f.clamp(0.0, sr * 0.4999) } else { 0.0 };
    (PI * f / sr).tan()
}

/// A trapezoidal one-pole low / high-pass (the odd stage of an odd-order Butterworth).
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePole {
    s: f64,
    g: f64,
    high: bool,
    /// The prewarped cut-off, for [`OnePole::magnitude`].
    w: f64,
}

impl OnePole {
    pub fn new(high: bool, sr: f64, f0: f64) -> OnePole {
        let mut o = OnePole { high, ..OnePole::default() };
        o.set(sr, f0);
        o
    }
    /// Change the cut-off, keeping the state.
    pub fn set(&mut self, sr: f64, f0: f64) {
        let sr = if sr.is_finite() && sr > 0.0 { sr } else { 48_000.0 };
        let f0 = if f0.is_finite() { f0.clamp(1.0, sr * MAX_F_RATIO) } else { 1000.0 };
        let w = (PI * f0 / sr).tan();
        self.g = w / (1.0 + w);
        self.w = w;
    }
    /// The exact magnitude (linear) at `f` Hz for sample rate `sr`.
    pub fn magnitude(&self, f: f64, sr: f64) -> f64 {
        if self.w <= 0.0 || sr.is_nan() || sr <= 0.0 {
            return 1.0;
        }
        let t = bilinear_tan(f, sr) / self.w;
        let d = (1.0 + t * t).sqrt();
        if self.high { t / d } else { 1.0 / d }
    }
    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let x = if x.is_finite() { x } else { 0.0 };
        let v = (x - self.s) * self.g;
        let lp = v + self.s;
        self.s = flush(lp + v);
        if self.high { x - lp } else { lp }
    }
    pub fn reset(&mut self) {
        self.s = 0.0;
    }
    pub fn state(&self) -> f64 {
        self.s
    }
}

/// The quality factors of the second-order stages of an `order`-pole Butterworth filter
/// (`order` 1 … 8 = 6 … 48 dB/oct), sharpest last, and whether it has a one-pole stage (odd
/// orders). Stage k's poles sit at angle (2k + 1)π / (2·order) from the imaginary axis, so
/// Q = 1 / (2 sin((2k + 1)π / (2·order))).
pub fn butterworth_qs(order: u32) -> (Vec<f64>, bool) {
    let n = order.clamp(1, 8);
    let mut qs: Vec<f64> = (0..n / 2).map(|k| 1.0 / (2.0 * ((2 * k + 1) as f64 * PI / (2 * n) as f64).sin())).collect();
    qs.reverse();
    (qs, n % 2 == 1)
}

/// The steepest stage's Q of an `order`-pole Butterworth (its pre-roll is the cascade's).
pub fn butterworth_max_q(order: u32) -> f64 {
    let (qs, _) = butterworth_qs(order);
    qs.iter().copied().fold(0.5, f64::max)
}

/// A Butterworth low- or high-pass of `order` poles (6 dB/oct each) as a cascade of SVF stages
/// and, for odd orders, one one-pole stage. One channel.
#[derive(Clone, Debug, Default)]
pub struct Butterworth {
    stages: Vec<(Svf, f64)>,
    one: Option<OnePole>,
    high: bool,
}

impl Butterworth {
    pub fn new(high: bool, order: u32, sr: f64, f0: f64) -> Butterworth {
        let (qs, odd) = butterworth_qs(order);
        let mode = if high { SvfMode::HighPass } else { SvfMode::LowPass };
        Butterworth { stages: qs.into_iter().map(|q| (Svf::new(mode, sr, f0, q), q)).collect(), one: odd.then(|| OnePole::new(high, sr, f0)), high }
    }
    /// Change the cut-off, keeping the state.
    pub fn set(&mut self, sr: f64, f0: f64) {
        let mode = if self.high { SvfMode::HighPass } else { SvfMode::LowPass };
        for (s, q) in &mut self.stages {
            s.set(mode, sr, f0, *q);
        }
        if let Some(o) = &mut self.one {
            o.set(sr, f0);
        }
    }
    #[inline]
    pub fn tick(&mut self, x: f64) -> f64 {
        let mut y = match &mut self.one {
            Some(o) => o.tick(x),
            None => x,
        };
        for (s, _) in &mut self.stages {
            y = s.tick(y);
        }
        y
    }
    pub fn reset(&mut self) {
        self.stages.iter_mut().for_each(|(s, _)| s.reset());
        if let Some(o) = &mut self.one {
            o.reset();
        }
    }
    /// The exact magnitude (linear) of the cascade at `f` Hz for sample rate `sr`.
    pub fn magnitude(&self, f: f64, sr: f64) -> f64 {
        let one = self.one.map_or(1.0, |o| o.magnitude(f, sr));
        self.stages.iter().fold(one, |m, (s, _)| m * s.magnitude(f, sr))
    }
    /// Is every stage's state exactly zero?
    pub fn is_silent(&self) -> bool {
        self.stages.iter().all(|(s, _)| s.state() == [0.0, 0.0]) && self.one.is_none_or(|o| o.state() == 0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: f64 = 48_000.0;

    /// |H(e^{jω})| in dB of a filter given by its impulse response (long enough to have decayed).
    fn measured_db(mut tick: impl FnMut(f64) -> f64, f: f64, len: usize) -> f64 {
        let w = 2.0 * PI * f / SR;
        let (mut re, mut im) = (0.0, 0.0);
        for n in 0..len {
            let h = tick(if n == 0 { 1.0 } else { 0.0 });
            re += h * (w * n as f64).cos();
            im -= h * (w * n as f64).sin();
        }
        20.0 * (re * re + im * im).sqrt().log10()
    }

    /// The RBJ cookbook biquad `[b0, b1, b2, a0, a1, a2]` for `mode`.
    fn rbj(mode: SvfMode, f0: f64, q: f64) -> [f64; 6] {
        let w0 = 2.0 * PI * f0 / SR;
        let (c, s) = (w0.cos(), w0.sin());
        let alpha = s / (2.0 * q);
        match mode {
            SvfMode::LowPass => [(1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha],
            SvfMode::HighPass => [(1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha],
            SvfMode::BandPass => [alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * c, 1.0 - alpha],
            SvfMode::Notch => [1.0, -2.0 * c, 1.0, 1.0 + alpha, -2.0 * c, 1.0 - alpha],
            SvfMode::Bell(db) => {
                let a = 10f64.powf(db / 40.0);
                [1.0 + alpha * a, -2.0 * c, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * c, 1.0 - alpha / a]
            }
            SvfMode::LowShelf(db) => {
                let a = 10f64.powf(db / 40.0);
                let r = 2.0 * a.sqrt() * alpha;
                [
                    a * ((a + 1.0) - (a - 1.0) * c + r),
                    2.0 * a * ((a - 1.0) - (a + 1.0) * c),
                    a * ((a + 1.0) - (a - 1.0) * c - r),
                    (a + 1.0) + (a - 1.0) * c + r,
                    -2.0 * ((a - 1.0) + (a + 1.0) * c),
                    (a + 1.0) + (a - 1.0) * c - r,
                ]
            }
            SvfMode::HighShelf(db) => {
                let a = 10f64.powf(db / 40.0);
                let r = 2.0 * a.sqrt() * alpha;
                [
                    a * ((a + 1.0) + (a - 1.0) * c + r),
                    -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
                    a * ((a + 1.0) + (a - 1.0) * c - r),
                    (a + 1.0) - (a - 1.0) * c + r,
                    2.0 * ((a - 1.0) - (a + 1.0) * c),
                    (a + 1.0) - (a - 1.0) * c - r,
                ]
            }
        }
    }

    fn biquad_db(c: [f64; 6], f: f64) -> f64 {
        let w = 2.0 * PI * f / SR;
        // z^-1 = e^{-jω}, z^-2 = e^{-2jω}
        let (c1, s1, c2, s2) = (w.cos(), w.sin(), (2.0 * w).cos(), (2.0 * w).sin());
        let (nr, ni) = (c[0] + c[1] * c1 + c[2] * c2, -(c[1] * s1 + c[2] * s2));
        let (dr, di) = (c[3] + c[4] * c1 + c[5] * c2, -(c[4] * s1 + c[5] * s2));
        10.0 * ((nr * nr + ni * ni) / (dr * dr + di * di)).log10()
    }

    /// Analytic magnitude of a bilinear (prewarped) Butterworth of `order` poles.
    fn butterworth_db(high: bool, order: u32, fc: f64, f: f64) -> f64 {
        let r = (PI * f / SR).tan() / (PI * fc / SR).tan();
        let r = if high { 1.0 / r } else { r };
        -10.0 * (1.0 + r.powi(2 * order as i32)).log10()
    }

    #[test]
    fn svf_matches_the_cookbook_magnitudes() {
        let modes = [
            SvfMode::LowPass,
            SvfMode::HighPass,
            SvfMode::BandPass,
            SvfMode::Notch,
            SvfMode::Bell(6.0),
            SvfMode::Bell(-9.0),
            SvfMode::LowShelf(6.0),
            SvfMode::LowShelf(-12.0),
            SvfMode::HighShelf(9.0),
            SvfMode::HighShelf(-6.0),
        ];
        for mode in modes {
            for (f0, q) in [(1000.0, std::f64::consts::FRAC_1_SQRT_2), (200.0, 2.0), (6000.0, 0.5)] {
                let c = rbj(mode, f0, q);
                for f in [50.0, 150.0, 400.0, 1000.0, 2500.0, 7000.0, 15000.0] {
                    // Skip the notch's null itself (−∞ dB on both sides).
                    if matches!(mode, SvfMode::Notch) && (f - f0).abs() < 1.0 {
                        continue;
                    }
                    let mut s = Svf::new(mode, SR, f0, q);
                    let got = measured_db(|x| s.tick(x), f, 96_000);
                    let want = biquad_db(c, f);
                    assert!((got - want).abs() < 0.05, "{mode:?} f0={f0} q={q} at {f} Hz: {got:.3} dB vs {want:.3} dB");
                }
            }
        }
    }

    #[test]
    fn butterworth_cascades_match_the_analytic_response_and_slope() {
        let fc = 1000.0;
        for high in [false, true] {
            for order in 1..=8 {
                let probe = [fc / 4.0, fc / 2.0, fc, fc * 2.0, fc * 4.0];
                for f in probe {
                    let mut b = Butterworth::new(high, order, SR, fc);
                    let got = measured_db(|x| b.tick(x), f, 48_000);
                    let want = butterworth_db(high, order, fc, f);
                    assert!((got - want).abs() < 0.05, "high={high} order={order} at {f} Hz: {got:.3} vs {want:.3}");
                }
            }
        }
        // 12 / 24 / 48 dB/oct: one and two octaves past the cut-off of the low-pass, the drop over the
        // second octave is the nominal slope (a little steeper: the bilinear transform squeezes the top).
        for (order, slope) in [(2u32, 12.04), (4, 24.08), (8, 48.16)] {
            let mut a = Butterworth::new(false, order, SR, fc);
            let one = measured_db(|x| a.tick(x), fc * 2.0, 48_000);
            let mut b = Butterworth::new(false, order, SR, fc);
            let two = measured_db(|x| b.tick(x), fc * 4.0, 48_000);
            let drop = one - two;
            assert!(drop > slope - 0.5 && drop < slope + 1.5, "order {order}: {drop:.2} dB over the second octave");
            assert!(one < -(slope - 0.5), "order {order}: {one:.2} dB one octave past");
        }
    }

    #[test]
    fn butterworth_q_table() {
        let (q2, odd2) = butterworth_qs(2);
        assert!(!odd2 && q2.len() == 1 && (q2[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
        let (q3, odd3) = butterworth_qs(3);
        assert!(odd3 && q3.len() == 1 && (q3[0] - 1.0).abs() < 1e-12);
        let (q4, _) = butterworth_qs(4);
        assert!((q4[0] - 0.541_196).abs() < 1e-5 && (q4[1] - 1.306_563).abs() < 1e-5);
        assert!((butterworth_max_q(8) - 2.562_915).abs() < 1e-5);
        assert!(butterworth_qs(1).0.is_empty() && butterworth_qs(1).1);
    }

    #[test]
    fn settle_seconds_matches_the_review_numbers() {
        // 20 Hz 48 dB/oct: the sharpest stage (Q 2.56) needs about 0.56 s.
        assert!((settle_seconds(20.0, butterworth_max_q(8)) - 0.563).abs() < 0.005);
        // A 50 Hz notch at Q 30: about 2.6 s.
        assert!((settle_seconds(50.0, 30.0) - 2.635).abs() < 0.01);
    }

    #[test]
    fn ramp_interpolates_log_frequency() {
        let r = Ramp::log(100.0, 10_000.0);
        assert!((r.at(0.5) - 1000.0).abs() < 1e-9, "{}", r.at(0.5));
        assert_eq!(r.at(0.0), 100.0);
        assert_eq!(r.at(1.0), 10_000.0);
        let l = Ramp::linear(-12.0, 6.0);
        assert!((l.at(0.5) + 3.0).abs() < 1e-12);
        // Out-of-range fractions clamp; a non-positive end falls back to the straight line.
        assert_eq!(r.at(2.0), 10_000.0);
        assert!((Ramp::log(0.0, 10.0).at(0.5) - 5.0).abs() < 1e-12);
    }

    /// A deterministic noise burst in −1 … 1.
    fn noise(i: usize) -> f64 {
        let mut x = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 29;
        (x >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    }

    #[test]
    fn svf_is_silent_after_silence() {
        let modes =
            [SvfMode::LowPass, SvfMode::HighPass, SvfMode::BandPass, SvfMode::Notch, SvfMode::Bell(6.0), SvfMode::LowShelf(-6.0), SvfMode::HighShelf(6.0)];
        for mode in modes {
            let mut s = Svf::new(mode, SR, 1000.0, 2.0);
            for i in 0..4800 {
                s.tick(noise(i));
            }
            let mut last = 1.0;
            for _ in 0..96_000 {
                last = s.tick(0.0);
            }
            assert_eq!(s.state(), [0.0, 0.0], "{mode:?}");
            assert_eq!(last, 0.0, "{mode:?}");
        }
        let mut b = Butterworth::new(true, 8, SR, 100.0);
        let mut o = Butterworth::new(false, 7, SR, 100.0);
        for i in 0..4800 {
            b.tick(noise(i));
            o.tick(noise(i));
        }
        for _ in 0..96_000 {
            b.tick(0.0);
            o.tick(0.0);
        }
        assert!(b.is_silent() && o.is_silent());
    }

    #[test]
    fn no_nan_on_dc_or_square_input() {
        let modes =
            [SvfMode::LowPass, SvfMode::HighPass, SvfMode::BandPass, SvfMode::Notch, SvfMode::Bell(12.0), SvfMode::LowShelf(12.0), SvfMode::HighShelf(-12.0)];
        for mode in modes {
            for (f0, q) in [(20.0, 0.5), (1000.0, 10.0), (23_000.0, 0.707)] {
                let mut dc = Svf::new(mode, SR, f0, q);
                let mut sq = Svf::new(mode, SR, f0, q);
                for i in 0..48_000 {
                    let a = dc.tick(1.0);
                    let b = sq.tick(if (i / 240) % 2 == 0 { 1.0 } else { -1.0 });
                    assert!(a.is_finite() && b.is_finite(), "{mode:?} f0={f0} q={q} at {i}");
                    assert!(a.abs() < 100.0 && b.abs() < 100.0, "{mode:?} f0={f0} q={q} at {i}: {a} {b}");
                }
            }
        }
        // NaN / infinite input reads as silence and never poisons the state.
        let mut s = Svf::new(SvfMode::LowPass, SR, 1000.0, 0.707);
        assert!(s.tick(f64::NAN).is_finite() && s.tick(f64::INFINITY).is_finite());
        assert_eq!(s.state(), [0.0, 0.0]);
    }

    #[test]
    fn svf_stays_bounded_under_fast_modulation() {
        // A resonant band-pass whose cut-off jumps between 50 Hz and 15 kHz every 16 samples.
        let mut s = Svf::new(SvfMode::BandPass, SR, 1000.0, 8.0);
        let mut peak: f64 = 0.0;
        for i in 0..96_000 {
            if i % 16 == 0 {
                let f = if (i / 16) % 2 == 0 { 50.0 } else { 15_000.0 };
                s.set(SvfMode::BandPass, SR, f, 8.0);
            }
            peak = peak.max(s.tick(noise(i)).abs());
        }
        assert!(peak.is_finite() && peak < 20.0, "{peak}");
    }

    /// `magnitude` is the filter's own response: it equals the measured impulse
    /// response's DFT for every SVF mode, the one-pole and odd / even Butterworth cascades.
    #[test]
    fn magnitude_matches_the_impulse_response() {
        let modes = [
            SvfMode::LowPass,
            SvfMode::HighPass,
            SvfMode::BandPass,
            SvfMode::Notch,
            SvfMode::Bell(6.0),
            SvfMode::Bell(-9.0),
            SvfMode::LowShelf(-4.0),
            SvfMode::HighShelf(7.5),
        ];
        for mode in modes {
            for f in [60.0, 700.0, 1_000.0, 3_100.0, 15_000.0] {
                let s = Svf::new(mode, SR, 1_000.0, 1.3);
                let mut run = s;
                let want = measured_db(|x| run.tick(x), f, 48_000);
                let got = 20.0 * s.magnitude(f, SR).max(1e-12).log10();
                if want > -80.0 {
                    assert!((got - want).abs() < 0.01, "{mode:?} at {f}: {got} vs {want}");
                }
            }
        }
        for (high, order) in [(true, 1), (false, 1), (true, 4), (false, 5), (true, 8)] {
            for f in [100.0, 450.0, 2_000.0] {
                let b = Butterworth::new(high, order, SR, 450.0);
                let mut run = b.clone();
                let want = measured_db(|x| run.tick(x), f, 48_000);
                let got = 20.0 * b.magnitude(f, SR).max(1e-12).log10();
                if want > -80.0 {
                    assert!((got - want).abs() < 0.01, "high {high} order {order} at {f}: {got} vs {want}");
                }
            }
        }
    }
}

//! Audio dynamics (Effect ▸ Audio): **Limiter** (true-peak brick wall with a fixed
//! lookahead), **De-esser**, **Expander** (a noise gate with range, ratio and hysteresis),
//! **Multiband Compressor** and **Stereo Width**, as rack effects ([`crate::audio_rack`]): their
//! parameters move smoothly under automation, any block split gives the same sound (the mixdown
//! runs them from a cleared state through their pre-roll) and the Limiter's lookahead is
//! compensated (its [`RackEffect::latency`]).
//!
//! The de-esser Speech Studio's Enhance runs ([`deess`]) lives here too, so both use the same
//! detector ([`DeessDetector`]). Its band filter is the verbatim transfer-function design (fixed
//! parameters); the effect realises the same band-pass as four state-variable sections, which stay
//! stable while `low` / `high` are automated.
//!
//! Upstream's Compressor, Gate and Stereo Mixer (`audio_fx`) are left alone: the Multiband
//! Compressor uses upstream's gain computer ([`audio_fx::compressor_gain_db`]); the Expander adds
//! range, ratio, hysteresis and detector filters next to the Gate; Stereo Width only does width
//! (balance, pan and phase of the whole signal stay in Stereo Mixer).

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::audio_dsp::{Butterworth, Svf, SvfMode, butterworth_max_q, settle_seconds};
use crate::audio_rack::{Piece, RackEffect, Step, passthrough, pieces};
use crate::loudness::{TruePeakLimiter, flush};
use crate::{EffectSpec, ParamSpec, Params, audio_fx, num, p, popup, slider};

pub const LIMITER_ID: &str = "ec.audio.limiter";
pub const DEESSER_ID: &str = "ec.audio.deesser";
pub const EXPANDER_ID: &str = "ec.audio.expander";
pub const MULTIBAND_ID: &str = "ec.audio.multiband";
pub const STEREO_WIDTH_ID: &str = "ec.audio.stereowidth";

fn spec(id: &'static str, name: &'static str, params: Vec<ParamSpec>) -> EffectSpec {
    EffectSpec { id, name, category: "Audio", params, render: passthrough, gpu: false, float: true }
}

fn check(id: &'static str, name: &'static str, on: bool) -> ParamSpec {
    p(id, name, Value::Bool(on), ParamUi::Checkbox)
}

#[inline]
fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

#[inline]
fn lin_to_db(v: f64) -> f64 {
    20.0 * v.max(1e-12).log10()
}

/// A sample as `f64`, NaN and infinity read as silence.
#[inline]
fn sane(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

/// `v` when finite, else `default` (a parameter never poisons a filter).
#[inline]
fn fin(v: f64, default: f64) -> f64 {
    if v.is_finite() { v } else { default }
}

/// One-pole smoothing coefficient for a time constant of `ms` milliseconds (0 ms: instant).
fn smoothing(ms: f64, sr: f64) -> f64 {
    if ms > 0.0 && sr > 0.0 { (-1.0 / (ms / 1000.0 * sr)).exp() } else { 0.0 }
}

/// The interleaved stereo frames of piece `pc` in `buf`.
fn frames_of<'b>(buf: &'b mut [f32], pc: &Piece) -> &'b mut [[f32; 2]] {
    let end = (pc.end * 2).min(buf.len());
    let start = (pc.start * 2).min(end);
    buf[start..end].as_chunks_mut::<2>().0
}

// ---------------------------------------------------------------------------------------------
// Limiter
// ---------------------------------------------------------------------------------------------

/// The Limiter's lookahead (ms). Fixed: a parameter would change the latency inside a span, and
/// the mixdown compensates one latency per block.
pub const LIMITER_LOOKAHEAD_MS: f64 = 1.5;

fn limiter_ceiling(p: &Params) -> f64 {
    fin(p.f("ceiling"), -1.0).clamp(-24.0, 0.0)
}

fn limiter_release(p: &Params) -> f64 {
    fin(p.f("release"), 50.0).clamp(1.0, 1000.0)
}

/// A stereo [`TruePeakLimiter`] with the effect's lookahead (`None` below the limiter's lowest
/// sample rate: the effect then passes the audio through).
fn new_limiter(rate: u32, ceiling: f64, release: f64) -> Option<TruePeakLimiter> {
    TruePeakLimiter::new(rate, 2, ceiling, LIMITER_LOOKAHEAD_MS, release).ok()
}

/// `ec.audio.limiter`: input gain into the shared true-peak limiter (`loudness`), linked stereo.
pub struct Limiter;

impl RackEffect for Limiter {
    fn spec(&self) -> EffectSpec {
        spec(
            LIMITER_ID,
            "Limiter",
            vec![
                p("inputGain", "Input Gain (dB)", num(0.0), slider(-24.0, 24.0, -12.0, 24.0, 2)),
                p("ceiling", "Ceiling (dBTP)", num(-1.0), slider(-24.0, 0.0, -24.0, 0.0, 2)),
                p("release", "Release (ms)", num(50.0), slider(1.0, 1000.0, 1.0, 1000.0, 2)),
            ],
        )
    }

    /// The lookahead plus nine release time constants (the released gain is then within e⁻⁹ of
    /// where a continuous run would have it). The framework adds the latency.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        (LIMITER_LOOKAHEAD_MS + 9.0 * limiter_release(p)) / 1000.0
    }

    fn latency(&self, _p: &Params, rate: u32) -> usize {
        new_limiter(rate, -1.0, 50.0).map_or(0, |l| l.latency_samples())
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        let Some(first) = steps.first() else { return };
        let Some(mut lim) = new_limiter(rate, limiter_ceiling(&first.params), limiter_release(&first.params)) else { return };
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            lim.set_ceiling(fin(pc.lin("ceiling"), -1.0).clamp(-24.0, 0.0));
            lim.set_release(fin(pc.lin("release"), 50.0).clamp(1.0, 1000.0));
            let gain = db_to_lin(fin(pc.lin("inputGain"), 0.0).clamp(-24.0, 24.0));
            let end = (pc.end * 2).min(buf.len());
            let chunk = &mut buf[(pc.start * 2).min(end)..end];
            if gain != 1.0 {
                for v in chunk.iter_mut() {
                    *v = (sane(*v) * gain) as f32;
                }
            }
            lim.process(chunk);
        });
    }
}

// ---------------------------------------------------------------------------------------------
// De-esser: Speech Studio's (moved from `ui-egui/src/tts/speech.rs`) and the effect
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
struct C(f64, f64);

impl C {
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: C) -> C {
        let d = o.0 * o.0 + o.1 * o.1;
        C((self.0 * o.0 + self.1 * o.1) / d, (self.1 * o.0 - self.0 * o.1) / d)
    }
    fn scale(self, k: f64) -> C {
        C(self.0 * k, self.1 * k)
    }
    fn sqrt(self) -> C {
        let r = (self.0 * self.0 + self.1 * self.1).sqrt();
        let re = ((r + self.0) / 2.0).max(0.0).sqrt();
        let im = ((r - self.0) / 2.0).max(0.0).sqrt();
        C(re, if self.1 < 0.0 { -im } else { im })
    }
}

/// Coefficients of the polynomial with these roots (highest power first), real parts.
fn poly(roots: &[C]) -> Vec<f64> {
    let mut c = vec![C(1.0, 0.0)];
    for r in roots {
        let mut n = vec![C(0.0, 0.0); c.len() + 1];
        for (i, v) in c.iter().enumerate() {
            n[i] = n[i].add(*v);
            n[i + 1] = n[i + 1].sub(v.mul(*r));
        }
        c = n;
    }
    c.into_iter().map(|v| v.0).collect()
}

/// scipy `butter(order, [lo, hi], btype="band")` as (b, a), `lo`/`hi` as fractions of Nyquist:
/// analog Butterworth prototype, band-pass transform, bilinear transform (scipy's own steps).
fn butter_bandpass(order: usize, lo: f64, hi: f64) -> (Vec<f64>, Vec<f64>) {
    let n = order as f64;
    // buttap: p = -exp(j·π·m / 2N), m = -N+1, -N+3, …, N-1.
    let proto: Vec<C> = (0..order)
        .map(|i| {
            let m = -n + 1.0 + 2.0 * i as f64;
            let t = std::f64::consts::PI * m / (2.0 * n);
            C(-t.cos(), -t.sin())
        })
        .collect();
    // Pre-warp (fs = 2).
    let w1 = 4.0 * (std::f64::consts::PI * lo / 2.0).tan();
    let w2 = 4.0 * (std::f64::consts::PI * hi / 2.0).tan();
    let (bw, wo) = (w2 - w1, (w1 * w2).sqrt());
    // lp2bp_zpk.
    let mut poles = vec![];
    for p in &proto {
        let pl = p.scale(bw / 2.0);
        let d = pl.mul(pl).sub(C(wo * wo, 0.0)).sqrt();
        poles.push(pl.add(d));
        poles.push(pl.sub(d));
    }
    let zeros = vec![C(0.0, 0.0); order];
    let k = bw.powi(order as i32);
    // bilinear_zpk (fs = 2 → 2·fs = 4).
    let f = C(4.0, 0.0);
    let zz: Vec<C> = zeros.iter().map(|z| f.add(*z).div(f.sub(*z))).chain(std::iter::repeat_n(C(-1.0, 0.0), poles.len() - zeros.len())).collect();
    let pz: Vec<C> = poles.iter().map(|p| f.add(*p).div(f.sub(*p))).collect();
    let num = zeros.iter().fold(C(1.0, 0.0), |acc, z| acc.mul(f.sub(*z)));
    let den = poles.iter().fold(C(1.0, 0.0), |acc, p| acc.mul(f.sub(*p)));
    let kz = k * num.div(den).0;
    let b = poly(&zz).into_iter().map(|v| v * kz).collect();
    (b, poly(&pz))
}

/// scipy `lfilter(b, a, x)` (direct form II transposed, zero initial state).
fn lfilter(b: &[f64], a: &[f64], x: &[f32]) -> Vec<f64> {
    let a0 = a.first().copied().filter(|v| *v != 0.0).unwrap_or(1.0);
    let n = b.len().max(a.len());
    let coef = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0) / a0;
    let mut z = vec![0.0f64; n];
    x.iter()
        .map(|&xi| {
            let xi = xi as f64;
            let y = coef(b, 0) * xi + z[0];
            for i in 1..n {
                z[i - 1] = coef(b, i) * xi + z.get(i).copied().unwrap_or(0.0) - coef(a, i) * y;
            }
            if let Some(l) = z.last_mut() {
                *l = 0.0;
            }
            y
        })
        .collect()
}

/// The de-esser's envelope and gain computer, shared by Speech Studio's [`deess`] and the
/// De-esser effect: a one-pole peak envelope of the band (`attack` while it rises, `release` while
/// it falls; both one-pole coefficients) and a hard-knee downward compressor above
/// `threshold_db` with `ratio`.
#[derive(Clone, Copy, Debug)]
pub struct DeessDetector {
    pub attack: f64,
    pub release: f64,
    pub threshold_db: f64,
    pub ratio: f64,
    level: f64,
}

impl DeessDetector {
    /// Times in milliseconds at sample rate `sr`; a cleared envelope.
    pub fn new(sr: f64, attack_ms: f64, release_ms: f64, threshold_db: f64, ratio: f64) -> DeessDetector {
        let mut d = DeessDetector { attack: 0.0, release: 0.0, threshold_db, ratio, level: 0.0 };
        d.set(sr, attack_ms, release_ms, threshold_db, ratio);
        d
    }

    /// Change the settings, keeping the envelope (safe to call every sub-block).
    pub fn set(&mut self, sr: f64, attack_ms: f64, release_ms: f64, threshold_db: f64, ratio: f64) {
        self.attack = if attack_ms > 0.0 { (-1.0 / (sr * attack_ms / 1000.0)).exp() } else { 0.0 };
        self.release = if release_ms > 0.0 { (-1.0 / (sr * release_ms / 1000.0)).exp() } else { 0.0 };
        self.threshold_db = threshold_db;
        self.ratio = ratio;
    }

    /// Feed one band sample (its magnitude is what counts); the linear gain for the band now.
    pub fn gain(&mut self, band_sample: f64) -> f64 {
        let x = band_sample.abs();
        let coef = if x > self.level { self.attack } else { self.release };
        self.level = flush(coef * self.level + (1.0 - coef) * x);
        let env_db = 20.0 * self.level.max(1e-8).log10();
        let over = (env_db - self.threshold_db).max(0.0);
        10f64.powf(-over * (1.0 - 1.0 / self.ratio) / 20.0)
    }
}

/// `deess_audio`: a split-band compressor on 4–9.5 kHz (4th-order Butterworth band), −30 dB
/// threshold, 4:1, 2 ms attack, 40 ms release. Tames the harsh 's' sounds ClearVoice's
/// super-resolution stage adds. (Speech Studio's Enhance, mono.)
pub fn deess(audio: &[f32], sr: u32) -> Vec<f32> {
    let srf = sr as f64;
    let (lo, hi) = (4000.0, (9500.0f64).min(srf / 2.0 * 0.999));
    if audio.is_empty() || lo >= hi {
        return audio.to_vec();
    }
    let nyq = srf / 2.0;
    let (b, a) = butter_bandpass(4, lo / nyq, hi / nyq);
    let sib = lfilter(&b, &a, audio);
    let mut detector = DeessDetector::new(srf, 2.0, 40.0, -30.0, 4.0);
    audio
        .iter()
        .zip(&sib)
        .map(|(a, s)| {
            let gain = detector.gain(*s);
            (*a as f64 - s + s * gain) as f32
        })
        .collect()
}

/// The De-esser's band edges at `sr`: `high` below 0.999 × Nyquist (as [`deess`]), `low` under it.
fn band_edges(sr: f64, low: f64, high: f64) -> (f64, f64) {
    let hi = fin(high, 9500.0).min(sr / 2.0 * 0.999).max(20.0);
    let lo = fin(low, 4000.0).max(10.0).min(hi * 0.95);
    (lo, hi)
}

/// [`butter_bandpass`]'s band-pass for `low … high` Hz as four second-order band-pass sections
/// `(f0 Hz, Q)` and the overall gain. The same analogue design (the 4th-order Butterworth
/// prototype's poles moved by the band-pass transform, edges pre-warped), so its bilinear
/// transform is the same filter: a section's SVF pre-warps at its own f0, which maps the pole pair
/// exactly where the global bilinear transform puts it.
fn band_sections(sr: f64, low: f64, high: f64) -> ([(f64, f64); 4], f64) {
    let (lo, hi) = band_edges(sr, low, high);
    let w1 = (PI * lo / sr).tan();
    let w2 = (PI * hi / sr).tan();
    let (bw, wo) = (w2 - w1, (w1 * w2).sqrt());
    // The prototype poles with a positive imaginary part (m = -3, -1); their conjugates give the
    // other halves of the four pole pairs.
    let moved = |m: f64| {
        let t = PI * m / 8.0;
        let pl = C(-t.cos(), -t.sin()).scale(bw / 2.0);
        let d = pl.mul(pl).sub(C(wo * wo, 0.0)).sqrt();
        [pl.add(d), pl.sub(d)]
    };
    let [a, b] = moved(-3.0);
    let [c, d] = moved(-1.0);
    let mut out = [(1000.0, FRAC_1_SQRT_2); 4];
    // H(s) = bw⁴ s⁴ / Π (s² + (ω/Q) s + ω²); each SVF section is (ω/Q) s / (s² + (ω/Q) s + ω²).
    let mut scale = bw.powi(4);
    for (o, q) in out.iter_mut().zip([a, b, c, d]) {
        let w = (q.0 * q.0 + q.1 * q.1).sqrt();
        let damp = (-2.0 * q.0).max(1e-12);
        *o = (w.atan() * sr / PI, w / damp);
        scale /= damp;
    }
    (out, scale)
}

/// One channel of the De-esser's band-pass.
#[derive(Clone, Copy, Debug, Default)]
struct DeessBand {
    sections: [Svf; 4],
    scale: f64,
}

impl DeessBand {
    fn set(&mut self, sr: f64, low: f64, high: f64) {
        let (secs, scale) = band_sections(sr, low, high);
        for (s, (f0, q)) in self.sections.iter_mut().zip(secs) {
            s.set(SvfMode::BandPass, sr, f0, q);
        }
        self.scale = scale;
    }
    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        let mut y = x;
        for s in &mut self.sections {
            y = s.tick(y);
        }
        y * self.scale
    }
}

/// `ec.audio.deesser`: a split-band compressor, stereo with a linked detector (the louder
/// channel's band). Listen outputs the band alone, to find the setting.
pub struct Deesser;

fn deess_times(p: &Params) -> (f64, f64) {
    (fin(p.f("attack"), 2.0).clamp(0.0, 100.0), fin(p.f("release"), 40.0).clamp(1.0, 1000.0))
}

impl RackEffect for Deesser {
    fn spec(&self) -> EffectSpec {
        spec(
            DEESSER_ID,
            "De-esser",
            vec![
                p("low", "Low Frequency (Hz)", num(4000.0), slider(500.0, 20000.0, 2000.0, 12000.0, 0)),
                p("high", "High Frequency (Hz)", num(9500.0), slider(500.0, 22000.0, 4000.0, 16000.0, 0)),
                p("threshold", "Threshold (dB)", num(-30.0), slider(-60.0, 0.0, -60.0, 0.0, 2)),
                p("ratio", "Ratio (x:1)", num(4.0), slider(1.0, 20.0, 1.0, 20.0, 2)),
                p("attack", "Attack (ms)", num(2.0), slider(0.0, 100.0, 0.0, 50.0, 2)),
                p("release", "Release (ms)", num(40.0), slider(1.0, 1000.0, 1.0, 500.0, 2)),
                check("listen", "Listen", false),
            ],
        )
    }

    fn preroll(&self, p: &Params, rate: u32) -> f64 {
        let (att, rel) = deess_times(p);
        let sr = f64::from(rate.max(1));
        let (secs, _) = band_sections(sr, p.f("low"), p.f("high"));
        let settle = secs.iter().map(|(f0, q)| settle_seconds(*f0, *q)).fold(0.0, f64::max);
        (9.0 * rel + 9.0 * att) / 1000.0 + settle
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let mut bands = [DeessBand::default(); 2];
        let mut detector = DeessDetector::new(sr, 2.0, 40.0, -30.0, 4.0);
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let (low, high) = (pc.log("low"), pc.log("high"));
            for b in &mut bands {
                b.set(sr, low, high);
            }
            let att = fin(pc.lin("attack"), 2.0).clamp(0.0, 100.0);
            let rel = fin(pc.lin("release"), 40.0).clamp(1.0, 1000.0);
            let ratio = fin(pc.lin("ratio"), 4.0).clamp(1.0, 20.0);
            detector.set(sr, att, rel, fin(pc.lin("threshold"), -30.0), ratio);
            let listen = pc.held().b("listen");
            for fr in frames_of(buf, &pc) {
                let x = [sane(fr[0]), sane(fr[1])];
                let band = [bands[0].tick(x[0]), bands[1].tick(x[1])];
                let gain = detector.gain(band[0].abs().max(band[1].abs()));
                for ((v, x), b) in fr.iter_mut().zip(x).zip(band) {
                    *v = if listen { b as f32 } else { (x - b + b * gain) as f32 };
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Expander
// ---------------------------------------------------------------------------------------------

/// Release of the Expander's level detector (a peak follower: instant attack).
const EXPANDER_DETECTOR_RELEASE_MS: f64 = 20.0;
/// Where a Range of −96 dB (a hard gate) takes the gain: muted.
const EXPANDER_FLOOR_DB: f64 = -120.0;

/// The Expander's settings for one sub-block.
struct ExpanderSettings {
    threshold: f64,
    /// Most attenuation, ≤ 0 dB ([`EXPANDER_FLOOR_DB`] for a hard gate).
    range: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    hold: usize,
    hysteresis: f64,
    low_cut: f64,
    high_cut: f64,
    detector_release: f64,
}

impl ExpanderSettings {
    fn at(pc: &Piece, sr: f64) -> ExpanderSettings {
        let range = fin(pc.lin("range"), -40.0).clamp(-96.0, 0.0);
        ExpanderSettings {
            threshold: fin(pc.lin("threshold"), -50.0),
            range: if range <= -96.0 { EXPANDER_FLOOR_DB } else { range },
            ratio: fin(pc.lin("ratio"), 2.0).clamp(1.0, 20.0),
            attack: smoothing(fin(pc.lin("attack"), 2.0).clamp(0.0, 500.0), sr),
            release: smoothing(fin(pc.lin("release"), 150.0).clamp(1.0, 4000.0), sr),
            hold: (fin(pc.lin("hold"), 50.0).clamp(0.0, 2500.0) / 1000.0 * sr) as usize,
            hysteresis: fin(pc.lin("hysteresis"), 3.0).clamp(0.0, 24.0),
            low_cut: fin(pc.log("detectorLowCut"), 0.0),
            high_cut: fin(pc.log("detectorHighCut"), 0.0),
            detector_release: smoothing(EXPANDER_DETECTOR_RELEASE_MS, sr),
        }
    }
}

/// The Expander's running state: detector filters, level, open / closed, gain (dB).
#[derive(Clone, Copy, Debug)]
struct ExpanderState {
    low_cut: [Svf; 2],
    high_cut: [Svf; 2],
    env: f64,
    open: bool,
    hold_left: usize,
    gain_db: f64,
}

impl Default for ExpanderState {
    fn default() -> Self {
        ExpanderState { low_cut: [Svf::default(); 2], high_cut: [Svf::default(); 2], env: 0.0, open: false, hold_left: 0, gain_db: 0.0 }
    }
}

impl ExpanderState {
    fn set(&mut self, sr: f64, s: &ExpanderSettings) {
        for f in &mut self.low_cut {
            if s.low_cut > 0.0 { f.set(SvfMode::HighPass, sr, s.low_cut, FRAC_1_SQRT_2) } else { f.reset() }
        }
        for f in &mut self.high_cut {
            if s.high_cut > 0.0 { f.set(SvfMode::LowPass, sr, s.high_cut, FRAC_1_SQRT_2) } else { f.reset() }
        }
    }

    /// The detector signal of one frame (the input through the detector filters that are on).
    #[inline]
    fn detect(&mut self, s: &ExpanderSettings, x: [f64; 2]) -> [f64; 2] {
        let mut d = x;
        for (c, v) in d.iter_mut().enumerate() {
            if s.low_cut > 0.0 {
                *v = self.low_cut[c].tick(*v);
            }
            if s.high_cut > 0.0 {
                *v = self.high_cut[c].tick(*v);
            }
        }
        d
    }

    /// The linear gain for this frame from its detector signal.
    #[inline]
    fn gain(&mut self, s: &ExpanderSettings, d: [f64; 2]) -> f64 {
        let peak = d[0].abs().max(d[1].abs());
        self.env = if peak > self.env { peak } else { flush(peak + (self.env - peak) * s.detector_release) };
        let level = lin_to_db(self.env);
        // Opens at the threshold, closes (after the hold) below threshold − hysteresis.
        if self.open {
            if level >= s.threshold - s.hysteresis {
                self.hold_left = s.hold;
            } else if self.hold_left > 0 {
                self.hold_left -= 1;
            } else {
                self.open = false;
            }
        } else if level >= s.threshold {
            self.open = true;
            self.hold_left = s.hold;
        }
        // Closed: downward expansion below the threshold, at most `range`.
        let target = if self.open { 0.0 } else { ((level - s.threshold) * (s.ratio - 1.0)).clamp(s.range, 0.0) };
        let k = if target > self.gain_db { s.attack } else { s.release };
        self.gain_db = target + (self.gain_db - target) * k;
        if (self.gain_db - target).abs() < 1e-9 {
            self.gain_db = target;
        }
        if self.gain_db <= EXPANDER_FLOOR_DB + 1.0 { 0.0 } else { db_to_lin(self.gain_db) }
    }
}

/// `ec.audio.expander`: a downward expander / noise gate (stereo-linked peak detector, optional
/// detector filters so rumble or hiss don't open it). Listen outputs the detector signal.
pub struct Expander;

impl RackEffect for Expander {
    fn spec(&self) -> EffectSpec {
        spec(
            EXPANDER_ID,
            "Expander",
            vec![
                p("threshold", "Threshold (dB)", num(-50.0), slider(-96.0, 0.0, -80.0, 0.0, 2)),
                p("range", "Range (dB)", num(-40.0), slider(-96.0, 0.0, -96.0, 0.0, 2)),
                p("ratio", "Ratio (1:x)", num(2.0), slider(1.0, 20.0, 1.0, 20.0, 2)),
                p("attack", "Attack (ms)", num(2.0), slider(0.0, 500.0, 0.0, 100.0, 2)),
                p("hold", "Hold (ms)", num(50.0), slider(0.0, 2500.0, 0.0, 500.0, 2)),
                p("release", "Release (ms)", num(150.0), slider(1.0, 4000.0, 1.0, 1000.0, 2)),
                p("hysteresis", "Hysteresis (dB)", num(3.0), slider(0.0, 24.0, 0.0, 12.0, 2)),
                p("detectorLowCut", "Detector Low Cut (Hz)", num(0.0), slider(0.0, 20000.0, 0.0, 1000.0, 0)),
                p("detectorHighCut", "Detector High Cut (Hz)", num(0.0), slider(0.0, 20000.0, 0.0, 20000.0, 0)),
                check("listen", "Listen to Detector", false),
            ],
        )
    }

    /// Gate's formula (9 × release + 9 × attack + hold + 10 ms), plus the level detector and the
    /// detector filters.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let rel = fin(p.f("release"), 150.0).clamp(1.0, 4000.0) / 1000.0;
        let att = fin(p.f("attack"), 2.0).clamp(0.0, 500.0) / 1000.0;
        let hold = fin(p.f("hold"), 50.0).clamp(0.0, 2500.0) / 1000.0;
        let filt = |f: f64| if f > 0.0 { settle_seconds(f, FRAC_1_SQRT_2) } else { 0.0 };
        let filters = filt(fin(p.f("detectorLowCut"), 0.0)) + filt(fin(p.f("detectorHighCut"), 0.0));
        9.0 * rel + 9.0 * att + hold + 0.01 + 9.0 * EXPANDER_DETECTOR_RELEASE_MS / 1000.0 + filters
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let mut st = ExpanderState::default();
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let s = ExpanderSettings::at(&pc, sr);
            st.set(sr, &s);
            let listen = pc.held().b("listen");
            for fr in frames_of(buf, &pc) {
                let x = [sane(fr[0]), sane(fr[1])];
                let d = st.detect(&s, x);
                let g = st.gain(&s, d);
                let out = if listen { d } else { [x[0] * g, x[1] * g] };
                *fr = [out[0] as f32, out[1] as f32];
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Multiband Compressor
// ---------------------------------------------------------------------------------------------

/// The `bands` popup (append-only: the index is stored).
pub const MULTIBAND_BANDS: [&str; 2] = ["3 Bands", "4 Bands"];

/// Per band: (threshold, ratio, attack, release, gain) ids and names.
const MB_BANDS: [[(&str, &str); 5]; 4] = [
    [
        ("band1Threshold", "Band 1 Threshold (dB)"),
        ("band1Ratio", "Band 1 Ratio (x:1)"),
        ("band1Attack", "Band 1 Attack (ms)"),
        ("band1Release", "Band 1 Release (ms)"),
        ("band1Gain", "Band 1 Gain (dB)"),
    ],
    [
        ("band2Threshold", "Band 2 Threshold (dB)"),
        ("band2Ratio", "Band 2 Ratio (x:1)"),
        ("band2Attack", "Band 2 Attack (ms)"),
        ("band2Release", "Band 2 Release (ms)"),
        ("band2Gain", "Band 2 Gain (dB)"),
    ],
    [
        ("band3Threshold", "Band 3 Threshold (dB)"),
        ("band3Ratio", "Band 3 Ratio (x:1)"),
        ("band3Attack", "Band 3 Attack (ms)"),
        ("band3Release", "Band 3 Release (ms)"),
        ("band3Gain", "Band 3 Gain (dB)"),
    ],
    [
        ("band4Threshold", "Band 4 Threshold (dB)"),
        ("band4Ratio", "Band 4 Ratio (x:1)"),
        ("band4Attack", "Band 4 Attack (ms)"),
        ("band4Release", "Band 4 Release (ms)"),
        ("band4Gain", "Band 4 Gain (dB)"),
    ],
];

const MB_XOVERS: [(&str, &str, f64); 3] =
    [("xover1", "Crossover 1 (Hz)", 200.0), ("xover2", "Crossover 2 (Hz)", 2000.0), ("xover3", "Crossover 3 (Hz)", 8000.0)];

/// Is the 4-band layout selected?
fn mb_four(p: &Params) -> bool {
    p.e("bands") == 1
}

/// A band's (attack, release) in ms.
fn mb_times(p: &Params, ids: &[(&str, &str); 5]) -> (f64, f64) {
    let [_, _, (att, _), (rel, _), _] = *ids;
    (fin(p.f(att), 10.0).clamp(0.0, 500.0), fin(p.f(rel), 150.0).clamp(1.0, 4000.0))
}

/// The crossover frequencies, ascending (a lower crossover set above the next one moves it up).
fn mb_crossovers(f: impl Fn(&str) -> f64) -> [f64; 3] {
    let x1 = fin(f(MB_XOVERS[0].0), 200.0).clamp(20.0, 20000.0);
    let x2 = fin(f(MB_XOVERS[1].0), 2000.0).clamp(x1, 20000.0);
    let x3 = fin(f(MB_XOVERS[2].0), 8000.0).clamp(x2, 20000.0);
    [x1, x2, x3]
}

/// A Linkwitz-Riley 4th-order low- or high-pass: two 2nd-order Butterworth SVF stages.
#[derive(Clone, Copy, Debug, Default)]
struct Lr4 {
    a: Svf,
    b: Svf,
}

impl Lr4 {
    fn set(&mut self, mode: SvfMode, sr: f64, f: f64) {
        // The one stage of a 2nd-order Butterworth (`audio_dsp::butterworth_qs(2)`), twice.
        self.a.set(mode, sr, f, FRAC_1_SQRT_2);
        self.b.set(mode, sr, f, FRAC_1_SQRT_2);
    }
    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        self.b.tick(self.a.tick(x))
    }
    fn reset(&mut self) {
        self.a.reset();
        self.b.reset();
    }
    #[cfg(test)]
    fn is_silent(&self) -> bool {
        self.a.state() == [0.0, 0.0] && self.b.state() == [0.0, 0.0]
    }
}

/// The all-pass an LR4 crossover's two halves sum to: (s² − √2 s + 1) / (s² + √2 s + 1) =
/// 2 · notch − 1 for the Q = 1/√2 notch (notch + band-pass = 1, notch − band-pass = all-pass).
#[derive(Clone, Copy, Debug, Default)]
struct AllPass(Svf);

impl AllPass {
    fn set(&mut self, sr: f64, f: f64) {
        self.0.set(SvfMode::Notch, sr, f, FRAC_1_SQRT_2);
    }
    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        2.0 * self.0.tick(x) - x
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    #[cfg(test)]
    fn is_silent(&self) -> bool {
        self.0.state() == [0.0, 0.0]
    }
}

/// One channel's crossover network. Split k cuts at crossover k; the lower bands go through the
/// all-passes of the splits they skip, so the bands sum to an all-pass (flat magnitude):
/// b1 = AP3·AP2·LP1, b2 = AP3·LP2·HP1, b3 = LP3·HP2·HP1, b4 = HP3·HP2·HP1 (3 bands: no split 3).
#[derive(Clone, Copy, Debug, Default)]
struct MbChannel {
    lp: [Lr4; 3],
    hp: [Lr4; 3],
    /// Band 1 through split 2's all-pass, band 1 through split 3's, band 2 through split 3's.
    ap: [AllPass; 3],
}

impl MbChannel {
    fn set(&mut self, sr: f64, x: [f64; 3], four: bool) {
        for ((lp, hp), f) in self.lp.iter_mut().zip(self.hp.iter_mut()).zip(x) {
            lp.set(SvfMode::LowPass, sr, f);
            hp.set(SvfMode::HighPass, sr, f);
        }
        self.ap[0].set(sr, x[1]);
        self.ap[1].set(sr, x[2]);
        self.ap[2].set(sr, x[2]);
        if !four {
            self.lp[2].reset();
            self.hp[2].reset();
            self.ap[1].reset();
            self.ap[2].reset();
        }
    }

    #[inline]
    fn split(&mut self, x: f64, four: bool) -> [f64; 4] {
        let l1 = self.lp[0].tick(x);
        let h1 = self.hp[0].tick(x);
        let l2 = self.lp[1].tick(h1);
        let h2 = self.hp[1].tick(h1);
        let b1 = self.ap[0].tick(l1);
        if four {
            let l3 = self.lp[2].tick(h2);
            let h3 = self.hp[2].tick(h2);
            [self.ap[1].tick(b1), self.ap[2].tick(l2), l3, h3]
        } else {
            [b1, l2, h2, 0.0]
        }
    }

    #[cfg(test)]
    fn is_silent(&self) -> bool {
        self.lp.iter().chain(&self.hp).all(Lr4::is_silent) && self.ap.iter().all(AllPass::is_silent)
    }
}

/// One band's compressor settings for a sub-block.
#[derive(Clone, Copy, Debug, Default)]
struct MbBand {
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    gain_db: f64,
}

/// The Multiband Compressor's running state.
#[derive(Clone, Copy, Debug, Default)]
struct MbState {
    ch: [MbChannel; 2],
    /// Each band's stereo-linked peak envelope (linear).
    env: [f64; 4],
}

impl MbState {
    /// One frame through the crossovers and the band compressors.
    #[inline]
    fn tick(&mut self, x: [f64; 2], four: bool, bands: &[MbBand; 4], out_gain: f64) -> [f64; 2] {
        let s = [self.ch[0].split(x[0], four), self.ch[1].split(x[1], four)];
        let n = if four { 4 } else { 3 };
        let mut out = [0.0f64; 2];
        for (k, (b, env)) in bands.iter().zip(self.env.iter_mut()).enumerate().take(n) {
            let peak = s[0][k].abs().max(s[1][k].abs());
            let coef = if peak > *env { b.attack } else { b.release };
            *env = flush(peak + (*env - peak) * coef);
            let g = db_to_lin(audio_fx::compressor_gain_db(lin_to_db(*env), b.threshold, b.ratio, 0.0) + b.gain_db);
            out[0] += s[0][k] * g;
            out[1] += s[1][k] * g;
        }
        [out[0] * out_gain, out[1] * out_gain]
    }

    #[cfg(test)]
    fn is_silent(&self) -> bool {
        self.ch.iter().all(MbChannel::is_silent) && self.env.iter().all(|e| *e == 0.0)
    }
}

/// `ec.audio.multiband`: three or four bands split by Linkwitz-Riley 24 dB/oct crossovers, each
/// with its own compressor (upstream's gain computer, hard knee) and make-up gain.
pub struct Multiband;

impl Multiband {
    fn run(steps: &[Step], buf: &mut [f32], rate: u32, st: &mut MbState) {
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let four = mb_four(pc.held());
            let x = mb_crossovers(|id| pc.log(id));
            for c in &mut st.ch {
                c.set(sr, x, four);
            }
            let mut bands = [MbBand::default(); 4];
            for (b, ids) in bands.iter_mut().zip(MB_BANDS) {
                let [(th, _), (ratio, _), (att, _), (rel, _), (gain, _)] = ids;
                *b = MbBand {
                    threshold: fin(pc.lin(th), -18.0),
                    ratio: fin(pc.lin(ratio), 2.0).clamp(1.0, 20.0),
                    attack: smoothing(fin(pc.lin(att), 10.0).clamp(0.0, 500.0), sr),
                    release: smoothing(fin(pc.lin(rel), 150.0).clamp(1.0, 4000.0), sr),
                    gain_db: fin(pc.lin(gain), 0.0).clamp(-24.0, 24.0),
                };
            }
            let out_gain = db_to_lin(fin(pc.lin("outputGain"), 0.0).clamp(-24.0, 24.0));
            for fr in frames_of(buf, &pc) {
                let y = st.tick([sane(fr[0]), sane(fr[1])], four, &bands, out_gain);
                *fr = [y[0] as f32, y[1] as f32];
            }
        });
    }
}

impl RackEffect for Multiband {
    fn spec(&self) -> EffectSpec {
        let mut params = vec![p("bands", "Bands", Value::Enum(1), popup(&MULTIBAND_BANDS))];
        for (id, name, f) in MB_XOVERS {
            params.push(p(id, name, num(f), slider(20.0, 20000.0, 20.0, 16000.0, 0)));
        }
        for [(th, th_n), (ratio, ratio_n), (att, att_n), (rel, rel_n), (gain, gain_n)] in MB_BANDS {
            params.push(p(th, th_n, num(-18.0), slider(-60.0, 0.0, -60.0, 0.0, 2)));
            params.push(p(ratio, ratio_n, num(2.0), slider(1.0, 20.0, 1.0, 20.0, 2)));
            params.push(p(att, att_n, num(10.0), slider(0.0, 500.0, 0.0, 200.0, 2)));
            params.push(p(rel, rel_n, num(150.0), slider(1.0, 4000.0, 1.0, 1000.0, 2)));
            params.push(p(gain, gain_n, num(0.0), slider(-24.0, 24.0, -24.0, 24.0, 2)));
        }
        params.push(p("outputGain", "Output Gain (dB)", num(0.0), slider(-24.0, 24.0, -24.0, 24.0, 2)));
        spec(MULTIBAND_ID, "Multiband Compressor", params)
    }

    /// The slowest active band's compressor (Compressor's formula) plus the crossovers: the lowest
    /// crossover's LR4 (two stages) and the all-passes are the slowest filters.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let n = if mb_four(p) { 4 } else { 3 };
        let comp = MB_BANDS
            .iter()
            .take(n)
            .map(|ids| {
                let (att, rel) = mb_times(p, ids);
                (9.0 * rel + 9.0 * att) / 1000.0 + 0.01
            })
            .fold(0.0, f64::max);
        let x = mb_crossovers(|id| p.f(id));
        comp + 3.0 * settle_seconds(x[0], FRAC_1_SQRT_2)
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        let mut st = MbState::default();
        Multiband::run(steps, buf, rate, &mut st);
    }
}

// ---------------------------------------------------------------------------------------------
// Stereo Width
// ---------------------------------------------------------------------------------------------

/// Slope of Stereo Width's Mono Below filter on the side signal (36 dB/oct).
const MONO_BELOW_ORDER: u32 = 6;

/// `ec.audio.stereowidth`: mid/side width (M = (L + R) / 2, S = (L − R) / 2 × width), the side
/// signal high-passed at Mono Below (bass stays centred), then per-channel polarity and swap.
pub struct StereoWidth;

impl RackEffect for StereoWidth {
    fn spec(&self) -> EffectSpec {
        spec(
            STEREO_WIDTH_ID,
            "Stereo Width",
            vec![
                p("width", "Width (%)", num(100.0), slider(0.0, 200.0, 0.0, 200.0, 1)),
                p("monoBelow", "Mono Below (Hz)", num(0.0), slider(0.0, 1000.0, 0.0, 500.0, 0)),
                check("invertLeft", "Invert Left", false),
                check("invertRight", "Invert Right", false),
                check("swap", "Swap Channels", false),
            ],
        )
    }

    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let f = fin(p.f("monoBelow"), 0.0);
        if f > 0.0 { settle_seconds(f, butterworth_max_q(MONO_BELOW_ORDER)) } else { 0.0 }
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let mut side_hp = Butterworth::new(true, MONO_BELOW_ORDER, sr, 100.0);
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let width = fin(pc.lin("width"), 100.0).clamp(0.0, 200.0) / 100.0;
            let mono_below = fin(pc.log("monoBelow"), 0.0).min(sr / 2.0);
            let held = pc.held();
            let (inv_l, inv_r, swap) = (held.b("invertLeft"), held.b("invertRight"), held.b("swap"));
            if mono_below > 0.0 {
                side_hp.set(sr, mono_below);
            } else {
                side_hp.reset();
                // Width 100 % and everything off: the samples pass untouched (bit-exact).
                if width == 1.0 && !inv_l && !inv_r && !swap {
                    return;
                }
            }
            for fr in frames_of(buf, &pc) {
                let (l, r) = (sane(fr[0]), sane(fr[1]));
                let mid = (l + r) / 2.0;
                let mut side = (l - r) / 2.0;
                if mono_below > 0.0 {
                    side = side_hp.tick(side);
                }
                side *= width;
                let mut out = [mid + side, mid - side];
                if inv_l {
                    out[0] = -out[0];
                }
                if inv_r {
                    out[1] = -out[1];
                }
                if swap {
                    out.swap(0, 1);
                }
                *fr = [out[0] as f32, out[1] as f32];
            }
        });
    }
}

#[cfg(test)]
#[path = "audio_dyn_tests.rs"]
mod tests;

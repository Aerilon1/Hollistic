//! Audio restoration, Effect ▸ Audio:
//!
//! - **Noise Reduction** (`ec.audio.noisereduction`, cached class): a spectral gate against a
//!   learned noise profile (the hidden `profile` parameter, written by `audio.noiseProfile`).
//! - **Hum Removal** (`ec.audio.humremove`): attenuation-limited SVF notches at 50 / 60 Hz and its
//!   harmonics (`audio.detectHum` picks the fundamental).
//! - **Click Removal** (`ec.audio.declick`): linear-prediction residual detection, least-squares
//!   AR interpolation of each click.
//! - **Clip Fix** (`ec.audio.declip`): clipped runs rebuilt by AR interpolation that stays above
//!   the clip level.
//!
//! All parameter ids are flat (no `group/param`, see `audio_rack`). The analyses the commands
//! run (the quietest span, the noise profile, the hum fundamental) live here too, so the engine
//! commands stay thin.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use serde::{Deserialize, Serialize};

use crate::audio_dsp::{MAX_PREROLL, Svf, SvfMode, settle_seconds};
use crate::audio_rack::cached::{AudioJob, CachedAudio};
use crate::audio_rack::{RackEffect, Step, passthrough, pieces};
use crate::audio_stft::Stft;
use crate::{EffectSpec, ParamSpec, Params, num, p, popup, slider};

pub const NOISE_ID: &str = "ec.audio.noisereduction";
pub const HUM_ID: &str = "ec.audio.humremove";
pub const DECLICK_ID: &str = "ec.audio.declick";
pub const DECLIP_ID: &str = "ec.audio.declip";

/// Noise Reduction's hidden profile parameter (JSON, see [`Profile`]).
pub const PROFILE: &str = "profile";
/// Noise Reduction's `output` popup (append-only: the index is stored).
pub const NOISE_OUTPUTS: [&str; 2] = ["Reduced", "Residue"];
/// Hum Removal's `fundamental` popup and the frequency of each entry.
pub const HUM_FUNDAMENTALS: [&str; 2] = ["50 Hz", "60 Hz"];
pub const HUM_HZ: [f64; 2] = [50.0, 60.0];

fn spec(id: &'static str, name: &'static str, params: Vec<ParamSpec>) -> EffectSpec {
    EffectSpec { id, name, category: "Audio", params, render: passthrough, gpu: false, float: true }
}

#[inline]
fn fin(v: f64, default: f64) -> f64 {
    if v.is_finite() { v } else { default }
}

#[inline]
fn sane(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

/// The two channels of interleaved stereo `buf` as `f64`.
fn split(buf: &[f32]) -> [Vec<f64>; 2] {
    let n = buf.len() / 2;
    let mut ch = [Vec::with_capacity(n), Vec::with_capacity(n)];
    for fr in buf.as_chunks::<2>().0 {
        ch[0].push(sane(fr[0]));
        ch[1].push(sane(fr[1]));
    }
    ch
}

/// The parameters of the first step (the cached effects' key parameters are constant).
fn first(steps: &[Step]) -> Params {
    steps.first().map(|s| s.params.clone()).unwrap_or_default()
}

// ---------------------------------------------------------------- noise reduction

/// The STFT hop at `rate`: 10 ms, so 30-second chunks and context in hundredths of a second fall
/// on the frame grid (no seam between chunks rendered apart).
pub fn noise_hop(rate: u32) -> usize {
    ((f64::from(rate) / 100.0).round() as usize).max(2)
}

/// The STFT of Noise Reduction at `rate` (frames of 40 ms, a quarter hop).
pub fn noise_stft(rate: u32) -> Stft {
    let hop = noise_hop(rate);
    Stft::new(hop * 4, hop)
}

/// A learned noise profile: the mean power of each bin (dB, per unit of window energy, so
/// profiles compare across frame sizes) over a quiet stretch.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Profile {
    pub size: usize,
    pub rate: u32,
    pub db: Vec<f32>,
}

impl Profile {
    pub fn parse(s: &str) -> Option<Profile> {
        let p: Profile = serde_json::from_str(s).ok()?;
        (p.size >= 8 && p.rate > 0 && p.db.len() == p.size / 2 + 1).then_some(p)
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// The profile's power (linear) at each of `bins` bins of a `size`-point transform at `rate`
    /// (interpolated in frequency; past its own Nyquist the last bin holds).
    pub fn power_at(&self, size: usize, rate: u32) -> Vec<f64> {
        let bins = size / 2 + 1;
        let last = self.db.len().saturating_sub(1);
        (0..bins)
            .map(|k| {
                let hz = k as f64 * f64::from(rate) / size as f64;
                let pos = (hz * self.size as f64 / f64::from(self.rate)).clamp(0.0, last as f64);
                let i = pos.floor() as usize;
                let x = pos - i as f64;
                let a = f64::from(self.db.get(i).copied().unwrap_or(-200.0));
                let b = f64::from(self.db.get((i + 1).min(last)).copied().unwrap_or(-200.0));
                10f64.powf((a + (b - a) * x) / 10.0)
            })
            .collect()
    }
}

/// The per-bin power of frame `k` of both channels' frames, per unit of window energy.
fn frame_power(st: &Stft, l: &[rustfft::num_complex::Complex<f64>], r: &[rustfft::num_complex::Complex<f64>]) -> Vec<f64> {
    let e: f64 = st.window().iter().map(|w| w * w).sum::<f64>().max(1e-12);
    l.iter().zip(r).map(|(a, b)| 0.5 * (a.norm_sqr() + b.norm_sqr()) / e).collect()
}

/// The noise profile of interleaved stereo `stereo` at `rate` (mean bin power over the frames
/// wholly inside it; all its frames when it is shorter than one).
pub fn noise_profile(stereo: &[f32], rate: u32) -> Profile {
    let st = noise_stft(rate);
    let [l, r] = split(stereo);
    let (fl, fr) = (st.analyse(&l, 0), st.analyse(&r, 0));
    let (size, hop) = (st.size() as i64, st.hop() as i64);
    let len = l.len() as i64;
    let inside: Vec<usize> = (0..fl.bins.len()).filter(|k| (fl.first + *k as i64) * hop >= 0 && (fl.first + *k as i64) * hop + size <= len).collect();
    let pick: Vec<usize> = if inside.is_empty() { (0..fl.bins.len()).collect() } else { inside };
    let mut sum = vec![0.0f64; st.bins()];
    for k in &pick {
        for (s, v) in sum.iter_mut().zip(frame_power(&st, &fl.bins[*k], &fr.bins[*k])) {
            *s += v;
        }
    }
    let n = pick.len().max(1) as f64;
    Profile { size: st.size(), rate, db: sum.iter().map(|s| (10.0 * (s / n).max(1e-20).log10()) as f32).collect() }
}

/// The quietest `seconds`-long stretch of `stereo` at `rate` (50 ms RMS frames): its first frame
/// and length in frames. `None` when `stereo` is empty; the whole of it when shorter.
pub fn quietest_span(stereo: &[f32], rate: u32, seconds: f64) -> Option<(usize, usize)> {
    let frames = stereo.len() / 2;
    if frames == 0 {
        return None;
    }
    let step = ((f64::from(rate) * 0.05).round() as usize).max(1);
    let want = ((f64::from(rate) * seconds).round() as usize).max(step);
    if frames <= want {
        return Some((0, frames));
    }
    let powers: Vec<f64> = stereo.chunks(step * 2).map(|c| c.iter().map(|v| sane(*v).powi(2)).sum::<f64>() / c.len().max(1) as f64).collect();
    let per = want.div_ceil(step);
    let full = frames / step;
    if full < per {
        return Some((0, frames));
    }
    let mut best = (f64::INFINITY, 0usize);
    let mut sum: f64 = powers.iter().take(per).sum();
    for s in 0..=full - per {
        if s > 0 {
            sum += powers.get(s + per - 1).copied().unwrap_or(0.0) - powers.get(s - 1).copied().unwrap_or(0.0);
        }
        if sum < best.0 - 1e-15 {
            best = (sum, s);
        }
    }
    let start = best.1 * step;
    Some((start, want.min(frames - start)))
}

/// `ec.audio.noisereduction` (see the module docs and [`NoiseReduction::render`]).
pub struct NoiseReduction;

pub static NOISE_REDUCTION: NoiseReduction = NoiseReduction;

impl RackEffect for NoiseReduction {
    fn spec(&self) -> EffectSpec {
        spec(
            NOISE_ID,
            "Noise Reduction",
            vec![
                p(PROFILE, "Noise Profile", Value::Str(String::new()), ParamUi::Hidden),
                p("reduction", "Reduction (dB)", num(12.0), slider(0.0, 60.0, 0.0, 40.0, 1)),
                p("sensitivity", "Sensitivity (dB)", num(6.0), slider(-12.0, 24.0, 0.0, 18.0, 1)),
                p("smoothing", "Frequency Smoothing (bands)", num(3.0), slider(0.0, 12.0, 0.0, 12.0, 0)),
                p("attack", "Attack (ms)", num(20.0), slider(1.0, 500.0, 1.0, 200.0, 0)),
                p("release", "Release (ms)", num(150.0), slider(10.0, 2000.0, 10.0, 1000.0, 0)),
                p("output", "Output", Value::Enum(0), popup(&NOISE_OUTPUTS)),
            ],
        )
    }
    fn preroll(&self, _: &Params, _: u32) -> f64 {
        0.0
    }
    fn layers_only(&self) -> bool {
        true
    }
    fn process(&self, _: &[Step], _: &mut [f32], _: u32, _: f64) {}
    fn cached(&self) -> Option<&dyn CachedAudio> {
        Some(self)
    }
}

/// `v` rounded up to whole hundredths (a whole number of 10 ms hops).
fn hundredths(v: f64) -> f64 {
    (fin(v, 0.0).max(0.0) * 100.0).ceil() / 100.0
}

impl CachedAudio for NoiseReduction {
    fn version(&self) -> u32 {
        1
    }
    fn key_params(&self) -> &'static [&'static str] {
        &[PROFILE, "reduction", "sensitivity", "smoothing", "attack", "release"]
    }
    /// The release's memory (five time constants) and one frame, in whole hops.
    fn context(&self, p: &Params, _: u32) -> f64 {
        hundredths(5.0 * fin(p.f("release"), 150.0).clamp(10.0, 2000.0) / 1000.0 + 0.04)
    }
    /// The spectral gate: per bin, gain 1 where the (frequency-smoothed) power of both channels is
    /// above `profile + sensitivity`, `10^(−reduction/20)` below; the gains are averaged over
    /// `smoothing` neighbouring bins and follow attack / release from frame to frame. Both
    /// channels get the same gains. No (valid) profile: the input unchanged.
    fn render(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String> {
        let p = first(steps);
        let Some(profile) = Profile::parse(p.s(PROFILE)) else { return Ok(input.to_vec()) };
        let st = noise_stft(rate);
        let noise = profile.power_at(st.size(), rate);
        let sens = 10f64.powf(fin(p.f("sensitivity"), 6.0).clamp(-40.0, 40.0) / 10.0);
        let floor = 10f64.powf(-fin(p.f("reduction"), 12.0).clamp(0.0, 120.0) / 20.0);
        let sm = fin(p.f("smoothing"), 3.0).clamp(0.0, 64.0).round() as usize;
        let frame_s = st.hop() as f64 / f64::from(rate.max(1));
        let coef = |ms: f64| (-frame_s / (ms / 1000.0).max(1e-4)).exp();
        let (att, rel) = (coef(fin(p.f("attack"), 20.0).clamp(1.0, 500.0)), coef(fin(p.f("release"), 150.0).clamp(10.0, 2000.0)));
        let [l, r] = split(input);
        let (mut fl, mut fr) = (st.analyse(&l, 0), st.analyse(&r, 0));
        let bins = st.bins();
        let mut g = vec![floor; bins];
        let total = fl.bins.len().max(1);
        for k in 0..fl.bins.len() {
            if k % 256 == 0 {
                if job.cancelled() {
                    return Err("cancelled".into());
                }
                job.progress(k as f32 / total as f32);
            }
            let pw = frame_power(&st, &fl.bins[k], &fr.bins[k]);
            // Prefix sums for the frequency smoothing of power and of the gains.
            let mean = |v: &[f64], i: usize| {
                let (a, b) = (i.saturating_sub(sm), (i + sm).min(bins - 1));
                v[a..=b].iter().sum::<f64>() / (b - a + 1) as f64
            };
            let open: Vec<f64> = (0..bins).map(|i| if mean(&pw, i) >= noise[i] * sens { 1.0 } else { floor }).collect();
            for i in 0..bins {
                let target = mean(&open, i);
                let c = if target > g[i] { att } else { rel };
                g[i] = target + c * (g[i] - target);
            }
            for (i, gi) in g.iter().enumerate() {
                fl.bins[k][i] *= *gi;
                fr.bins[k][i] *= *gi;
            }
        }
        let (yl, yr) = (st.synthesise(&fl, 0, l.len()), st.synthesise(&fr, 0, r.len()));
        job.progress(1.0);
        Ok(yl.iter().zip(&yr).flat_map(|(a, b)| [*a as f32, *b as f32]).collect())
    }
    /// `output` Reduced: the gated signal; Residue: what the gate removed (dry − wet).
    fn mix(&self, dry: &[f32], wet: &[f32], steps: &[Step], out: &mut [f32]) {
        let frames = out.len() / 2;
        pieces(steps, frames, |pc| {
            let residue = pc.held().e("output") == 1;
            for i in pc.start * 2..pc.end * 2 {
                let (Some(d), Some(w), Some(o)) = (dry.get(i), wet.get(i), out.get_mut(i)) else { continue };
                *o = if residue { d - w } else { *w };
            }
        });
    }
}

// ---------------------------------------------------------------- hum removal

/// `ec.audio.humremove`: a cascade of notches at `fundamental · k` (k = 1 … `harmonics`, below
/// 0.45 × the rate), each limited to `amount` dB of attenuation: `y = notch + a · (x − notch)`.
pub struct HumRemoval;

fn hum_f0(p: &Params) -> f64 {
    HUM_HZ.get(p.e("fundamental") as usize).copied().unwrap_or(50.0)
}

fn hum_harmonics(v: f64) -> usize {
    fin(v, 5.0).round().clamp(1.0, 10.0) as usize
}

impl RackEffect for HumRemoval {
    fn spec(&self) -> EffectSpec {
        spec(
            HUM_ID,
            "Hum Removal",
            vec![
                p("fundamental", "Fundamental", Value::Enum(0), popup(&HUM_FUNDAMENTALS)),
                p("harmonics", "Harmonics", num(5.0), slider(1.0, 10.0, 1.0, 10.0, 0)),
                p("q", "Q", num(30.0), slider(5.0, 100.0, 5.0, 100.0, 1)),
                p("amount", "Amount (dB)", num(-60.0), slider(-60.0, 0.0, -60.0, 0.0, 1)),
            ],
        )
    }
    /// The fundamental's notch settles slowest (≈ 2.6 s at 50 Hz, Q 30).
    fn preroll(&self, p: &Params, _: u32) -> f64 {
        settle_seconds(hum_f0(p), fin(p.f("q"), 30.0).clamp(5.0, 100.0)).min(MAX_PREROLL)
    }
    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let mut notches = [[Svf::default(); 10]; 2];
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let held = pc.held();
            let f0 = hum_f0(held);
            let n = hum_harmonics(pc.lin("harmonics")).min(((sr * 0.45) / f0).floor().max(0.0) as usize);
            let q = fin(pc.lin("q"), 30.0).clamp(5.0, 100.0);
            let a = 10f64.powf(fin(pc.lin("amount"), -60.0).clamp(-120.0, 0.0) / 20.0);
            for ch in notches.iter_mut() {
                for (k, f) in ch.iter_mut().enumerate().take(n) {
                    f.set(SvfMode::Notch, sr, f0 * (k + 1) as f64, q);
                }
            }
            let end = (pc.end * 2).min(buf.len());
            for fr in buf[(pc.start * 2).min(end)..end].as_chunks_mut::<2>().0 {
                for (c, s) in fr.iter_mut().enumerate() {
                    let mut y = sane(*s);
                    for f in notches[c].iter_mut().take(n) {
                        let nt = f.tick(y);
                        y = nt + a * (y - nt);
                    }
                    *s = y as f32;
                }
            }
        });
    }
}

/// Goertzel power of `x` at `hz` (sample rate `sr`).
fn goertzel(x: &[f64], hz: f64, sr: f64) -> f64 {
    let w = std::f64::consts::TAU * hz / sr;
    let c = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for v in x {
        let s0 = v + c * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - c * s1 * s2).max(0.0)
}

/// The hum fundamental of `stereo` at `rate`: the index into [`HUM_HZ`] whose fundamental and
/// first four harmonics carry the most energy (Goertzel over the mono sum).
pub fn detect_hum(stereo: &[f32], rate: u32) -> usize {
    let mono: Vec<f64> = stereo.as_chunks::<2>().0.iter().map(|f| 0.5 * (sane(f[0]) + sane(f[1]))).collect();
    let sr = f64::from(rate.max(1));
    let energy = |f0: f64| (1..=5).map(|k| f0 * k as f64).filter(|f| *f < sr * 0.45).map(|f| goertzel(&mono, f, sr)).sum::<f64>();
    let (e50, e60) = (energy(HUM_HZ[0]), energy(HUM_HZ[1]));
    usize::from(e60 > e50)
}

// ---------------------------------------------------------------- linear prediction

/// AR order of Click Removal and Clip Fix.
pub const AR_ORDER: usize = 32;

/// The order-`p` linear predictor of `x` (`x[n] ≈ Σ a[k] · x[n − 1 − k]`) by the autocorrelation
/// method over a Hann window (Levinson–Durbin, a little white-noise correction).
pub fn lpc(x: &[f64], p: usize) -> Vec<f64> {
    let n = x.len();
    if n <= p + 1 {
        return vec![0.0; p];
    }
    let w: Vec<f64> = (0..n).map(|i| x[i] * (0.5 - 0.5 * (std::f64::consts::TAU * (i as f64 + 0.5) / n as f64).cos())).collect();
    let mut r: Vec<f64> = (0..=p).map(|k| (k..n).map(|i| w[i] * w[i - k]).sum()).collect();
    if r[0] <= 1e-30 {
        return vec![0.0; p];
    }
    r[0] *= 1.0 + 1e-9;
    levinson(&r, p)
}

fn levinson(r: &[f64], p: usize) -> Vec<f64> {
    let mut a = vec![0.0f64; p];
    let mut err = r[0];
    for i in 0..p {
        let mut acc = r[i + 1];
        for j in 0..i {
            acc -= a[j] * r[i - j];
        }
        let k = if err > 0.0 { acc / err } else { 0.0 };
        let prev = a.clone();
        a[i] = k;
        for j in 0..i {
            a[j] = prev[j] - k * prev[i - 1 - j];
        }
        err *= 1.0 - k * k;
        if err <= 0.0 {
            break;
        }
    }
    a
}

/// The prediction residual of sample `n` of `x` with predictor `a` (`n ≥ a.len()`).
#[inline]
fn residual(x: &[f64], a: &[f64], n: usize) -> f64 {
    let mut e = x[n];
    for (k, ak) in a.iter().enumerate() {
        e -= ak * x[n - 1 - k];
    }
    e
}

/// The backward prediction residual of sample `n` (`x[n]` from the `p` samples after it; the
/// same predictor, as for any stationary signal; `n + p < x.len()`).
#[inline]
fn back_residual(x: &[f64], a: &[f64], n: usize) -> f64 {
    let mut e = x[n];
    for (k, ak) in a.iter().enumerate() {
        e -= ak * x[n + 1 + k];
    }
    e
}

/// Solve `m · v = b` (`m` symmetric positive (semi)definite, `n × n` row-major) by Gaussian
/// elimination with partial pivoting; `None` when singular.
fn solve(mut m: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for c in 0..n {
        let piv = (c..n).max_by(|i, j| m[i * n + c].abs().total_cmp(&m[j * n + c].abs()))?;
        if m[piv * n + c].abs() < 1e-300 {
            return None;
        }
        if piv != c {
            for k in 0..n {
                m.swap(c * n + k, piv * n + k);
            }
            b.swap(c, piv);
        }
        for r in c + 1..n {
            let f = m[r * n + c] / m[c * n + c];
            if f != 0.0 {
                for k in c..n {
                    m[r * n + k] -= f * m[c * n + k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    let mut v = vec![0.0f64; n];
    for c in (0..n).rev() {
        let s: f64 = (c + 1..n).map(|k| m[c * n + k] * v[k]).sum();
        v[c] = (b[c] - s) / m[c * n + c];
    }
    v.iter().all(|x| x.is_finite()).then_some(v)
}

/// Least-squares AR interpolation: the samples `x[s .. e)` that minimise the prediction error of
/// `x[s .. e + p)` under predictor `a` (`p = a.len()`), the samples around them as they are.
/// Needs `s ≥ p` and `e + p ≤ x.len()`; returns `None` otherwise.
pub fn lsar(x: &[f64], s: usize, e: usize, a: &[f64]) -> Option<Vec<f64>> {
    let p = a.len();
    if s < p || e <= s || e + p > x.len() {
        return None;
    }
    let m = e - s;
    // The prediction filter c = [1, −a1, …, −ap]: residual(n) = Σ_j c[j] · x[n − j].
    let c: Vec<f64> = std::iter::once(1.0).chain(a.iter().map(|v| -v)).collect();
    // AᵀA is a banded Toeplitz matrix (every unknown sees all p + 1 taps of
    // the filter, so entry (u, v) is c's autocorrelation at lag |u − v|, zero past p): its lower
    // band `ata[u · (p + 1) + d]` = (u, u − d), solved by a banded Cholesky in O(m · p²). The dense
    // m × m assembly and elimination cost 3.8 s of a core per second of a clipped 25 Hz tone.
    let w = p + 1;
    let r: Vec<f64> = (0..w).map(|d| c.iter().zip(&c[d..]).map(|(a, b)| a * b).sum()).collect();
    let ridge = r[0] * 1e-10 + 1e-15;
    let mut ata = vec![0.0f64; m * w];
    for u in 0..m {
        for d in 0..=u.min(p) {
            ata[u * w + d] = r[d] + if d == 0 { ridge } else { 0.0 };
        }
    }
    let mut atb = vec![0.0f64; m];
    for n in s..e + p {
        // Row n: the coefficient of unknown u = x[s + u] is c[n − s − u]; the known part is the rest.
        let known: f64 = c.iter().enumerate().filter_map(|(j, cj)| n.checked_sub(j).filter(|i| !(s..e).contains(i)).map(|i| cj * x[i])).sum();
        for (j, cj) in c.iter().enumerate() {
            if let Some(u) = n.checked_sub(j).filter(|i| (s..e).contains(i)).map(|i| i - s) {
                atb[u] -= cj * known;
            }
        }
    }
    solve_banded(ata, atb, m, p)
}

/// Solve `A · v = b` for a symmetric positive definite `n × n` `A` of
/// half-bandwidth `p`, given its lower band (`l[i · (p + 1) + d]` = `A[i][i − d]`), by a banded
/// Cholesky factorisation in place; `None` when it isn't positive definite or the result isn't finite.
fn solve_banded(mut l: Vec<f64>, mut b: Vec<f64>, n: usize, p: usize) -> Option<Vec<f64>> {
    let w = p + 1;
    let at = |i: usize, j: usize| i * w + (i - j);
    if l.len() < n * w || b.len() < n {
        return None;
    }
    for j in 0..n {
        let mut d = l[at(j, j)];
        for k in j.saturating_sub(p)..j {
            d -= l[at(j, k)] * l[at(j, k)];
        }
        if d.is_nan() || d <= 1e-300 {
            return None;
        }
        let d = d.sqrt();
        l[at(j, j)] = d;
        for i in j + 1..(j + w).min(n) {
            let mut s = l[at(i, j)];
            for k in i.saturating_sub(p)..j {
                s -= l[at(i, k)] * l[at(j, k)];
            }
            l[at(i, j)] = s / d;
        }
    }
    // L · y = b, then Lᵀ · v = y.
    for i in 0..n {
        let mut s = b[i];
        for k in i.saturating_sub(p)..i {
            s -= l[at(i, k)] * b[k];
        }
        b[i] = s / l[at(i, i)];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in i + 1..(i + w).min(n) {
            s -= l[at(k, i)] * b[k];
        }
        b[i] = s / l[at(i, i)];
    }
    b.truncate(n);
    b.iter().all(|x| x.is_finite()).then_some(b)
}

// ---------------------------------------------------------------- click removal

/// Click Removal's analysis block (ms, rounded to whole [`CLICK_GRID`]s): each block gets a
/// predictor fitted over a window of twice its length centred on it (the ≈ 20 ms window).
const CLICK_BLOCK_MS: f64 = 10.0;
/// The block is a multiple of this many frames, so the host's buffer grid
/// ([`RackEffect::grid`]) stays the block itself next to its 64 / 512-frame automation grids.
const CLICK_GRID: usize = 512;
/// Flagged samples this close (frames) belong to one click.
const CLICK_GAP: usize = 16;

/// `ec.audio.declick` (see [`Declick::process`]).
pub struct Declick;

fn declick_shape(p: &Params, rate: u32) -> (usize, usize, f64) {
    let sr = f64::from(rate.max(1));
    let block = ((CLICK_BLOCK_MS / 1000.0 * sr / CLICK_GRID as f64).round() as usize).max(1) * CLICK_GRID;
    let max_w = ((fin(p.f("maxWidth"), 2.0).clamp(0.1, 5.0) / 1000.0 * sr).round() as usize).max(1);
    (block, max_w, fin(p.f("threshold"), 30.0).clamp(1.0, 100.0))
}

/// Frames Click Removal looks ahead: a run's end, its interpolation context and the window of the
/// block its last flag sits in.
fn declick_lookahead(block: usize, max_w: usize) -> usize {
    max_w + CLICK_GAP + 2 * block + 2 * AR_ORDER + 2
}

impl RackEffect for Declick {
    fn spec(&self) -> EffectSpec {
        spec(
            DECLICK_ID,
            "Click Removal",
            vec![
                p("threshold", "Threshold", num(30.0), slider(1.0, 100.0, 1.0, 100.0, 1)),
                p("maxWidth", "Max Click Width (ms)", num(2.0), slider(0.1, 5.0, 0.1, 5.0, 2)),
            ],
        )
    }
    fn preroll(&self, p: &Params, rate: u32) -> f64 {
        let (block, max_w, _) = declick_shape(p, rate);
        (declick_lookahead(block, max_w) + block) as f64 / f64::from(rate.max(1))
    }
    fn latency(&self, p: &Params, rate: u32) -> usize {
        let (block, max_w, _) = declick_shape(p, rate);
        declick_lookahead(block, max_w)
    }
    /// The block: the host starts the buffer on it.
    fn grid(&self, p: &Params, rate: u32) -> usize {
        declick_shape(p, rate).0
    }
    /// Per channel: on a grid of ≈ 10 ms blocks from the buffer's first frame (which the host puts
    /// on the comp-sample grid, [`RackEffect::grid`]), a predictor of order 32 is fitted over the
    /// window of twice the block around each block; a sample whose residual exceeds `threshold` ×
    /// the window's median residual is flagged. Flags closer than [`CLICK_GAP`] form one click; a
    /// click no wider than `maxWidth` is rebuilt by [`lsar`] with its block's predictor. The output
    /// is delayed by the latency (the mixdown compensates it).
    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 || buf.len() < 4 {
            return;
        }
        let p = first(steps);
        let (block, max_w, thr) = declick_shape(&p, rate);
        let lat = declick_lookahead(block, max_w);
        // The grid from `start` (layer time) moved with a stretched layer's
        // speed, so its blocks differed between splits; the buffer's own frames are on the grid.
        let g0 = 0i64;
        let channels = split(buf);
        let mut out = channels.clone();
        for (c, x) in channels.iter().enumerate() {
            let n = x.len();
            let mut flags = vec![false; n];
            let mut coefs: Vec<(i64, Vec<f64>)> = vec![];
            let half = block as i64 / 2;
            let b_first = (g0 + AR_ORDER as i64 + half).div_euclid(block as i64);
            let mut b = b_first;
            loop {
                let bs = b * block as i64 - g0;
                let (ws, we) = (bs - half, bs + block as i64 + half);
                if we + AR_ORDER as i64 > n as i64 {
                    break;
                }
                b += 1;
                if ws < AR_ORDER as i64 {
                    continue;
                }
                let (ws, we, bs) = (ws as usize, we as usize, bs as usize);
                // Pass 1: a predictor of the whole window and its flags; pass 2: the predictor
                // refitted without the flagged samples (a loud click would bend it), flagged again.
                let mut a = lpc(&x[ws..we], AR_ORDER);
                let mut hit = vec![false; we - ws];
                for pass in 0..2 {
                    // Forward and backward residuals: a click is where both jump (the forward one
                    // also rings for `p` samples after it, the backward one before it).
                    let fwd: Vec<f64> = (ws..we).map(|i| residual(x, &a, i)).collect();
                    let bwd: Vec<f64> = (ws..we).map(|i| back_residual(x, &a, i)).collect();
                    let rms = (x[ws..we].iter().map(|v| v * v).sum::<f64>() / (we - ws) as f64).sqrt();
                    let limit = |r: &[f64]| {
                        let mut mags: Vec<f64> = r.iter().map(|v| v.abs()).collect();
                        let mid = mags.len() / 2;
                        mags.select_nth_unstable_by(mid, f64::total_cmp);
                        (thr * mags[mid]).max(1e-5).max(1e-4 * rms)
                    };
                    let (lf, lb) = (limit(&fwd), limit(&bwd));
                    for (k, h) in hit.iter_mut().enumerate() {
                        *h = fwd[k].abs() > lf && bwd[k].abs() > lb;
                    }
                    if pass == 1 || !hit.iter().any(|h| *h) {
                        break;
                    }
                    a = covariance_lpc(x, ws, we, AR_ORDER, &|i| i.checked_sub(ws).and_then(|k| hit.get(k)).copied().unwrap_or(false));
                }
                flags[bs..bs + block].copy_from_slice(&hit[bs - ws..bs - ws + block]);
                coefs.push((b - 1, a));
            }
            // Group the flags into clicks and rebuild the narrow ones.
            let mut i = 0;
            while i < n {
                if !flags[i] {
                    i += 1;
                    continue;
                }
                let s = i;
                let mut e = i + 1;
                let mut j = e;
                while j < n && j < e + CLICK_GAP {
                    if flags[j] {
                        e = j + 1;
                    }
                    j += 1;
                }
                i = e;
                if e - s > max_w {
                    continue;
                }
                let blk = (s as i64 + g0).div_euclid(block as i64);
                let Some((_, a)) = coefs.iter().find(|(k, _)| *k == blk) else { continue };
                // Rebuilt against what is already rebuilt (an earlier click nearby).
                if let Some(v) = lsar(&out[c], s, e, a) {
                    out[c][s..e].copy_from_slice(&v);
                }
            }
        }
        for (k, fr) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            for (c, s) in fr.iter_mut().enumerate() {
                *s = k.checked_sub(lat).map_or(0.0, |src| out[c][src] as f32);
            }
        }
    }
}

// ---------------------------------------------------------------- clip fix

/// `ec.audio.declip` (see [`Declip::process`]).
pub struct Declip;

/// Clip Fix's fitting window each side of a run (ms).
const CLIP_WINDOW_MS: f64 = 10.0;

fn declip_shape(p: &Params, rate: u32) -> (f64, usize, usize) {
    let sr = f64::from(rate.max(1));
    let thr = 10f64.powf(fin(p.f("threshold"), -0.1).clamp(-40.0, 0.0) / 20.0);
    let max_run = ((fin(p.f("maxRun"), 5.0).clamp(0.1, 20.0) / 1000.0 * sr).round() as usize).max(3);
    let win = ((CLIP_WINDOW_MS / 1000.0 * sr).round() as usize).max(AR_ORDER * 3);
    (thr, max_run, win)
}

fn declip_lookahead(max_run: usize, win: usize) -> usize {
    max_run + win + AR_ORDER + 2
}

impl RackEffect for Declip {
    fn spec(&self) -> EffectSpec {
        spec(
            DECLIP_ID,
            "Clip Fix",
            vec![
                p("threshold", "Clip Level (dBFS)", num(-0.1), slider(-40.0, 0.0, -12.0, 0.0, 2)),
                p("maxRun", "Max Clipped Run (ms)", num(5.0), slider(0.1, 20.0, 0.1, 20.0, 1)),
                p("outputGain", "Output Gain (dB)", num(-3.0), slider(-24.0, 6.0, -12.0, 6.0, 1)),
            ],
        )
    }
    fn preroll(&self, p: &Params, rate: u32) -> f64 {
        let (_, max_run, win) = declip_shape(p, rate);
        (2 * declip_lookahead(max_run, win)) as f64 / f64::from(rate.max(1))
    }
    fn latency(&self, p: &Params, rate: u32) -> usize {
        let (_, max_run, win) = declip_shape(p, rate);
        declip_lookahead(max_run, win)
    }
    /// Per channel: a run of ≥ 3 samples of one sign at or above the clip level, no longer than
    /// `maxRun`, is rebuilt by [`lsar`] with a predictor fitted (covariance method) on the unclipped
    /// samples within 10 ms of it; rebuilt samples that fall back under the clip level are held
    /// at it. Then `outputGain`; the output is delayed by the latency.
    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 || buf.len() < 4 {
            return;
        }
        let p = first(steps);
        let (thr, max_run, win) = declip_shape(&p, rate);
        let lat = declip_lookahead(max_run, win);
        let level = thr * (1.0 - 1e-6);
        let channels = split(buf);
        let mut out = channels.clone();
        for (c, x) in channels.iter().enumerate() {
            let n = x.len();
            let clipped = |i: usize| x[i].abs() >= level;
            let mut i = 0;
            while i < n {
                if !clipped(i) {
                    i += 1;
                    continue;
                }
                let sign = x[i].signum();
                let s = i;
                while i < n && clipped(i) && x[i].signum() == sign {
                    i += 1;
                }
                let e = i;
                if e - s < 3 || e - s > max_run || s < win + AR_ORDER || e + win + AR_ORDER > n {
                    continue;
                }
                let a = covariance_lpc(x, s - win, e + win, AR_ORDER, &|i| x[i].abs() >= level);
                if let Some(mut v) = lsar(x, s, e, &a) {
                    for y in v.iter_mut() {
                        if *y * sign < thr {
                            *y = sign * thr;
                        }
                    }
                    out[c][s..e].copy_from_slice(&v);
                }
            }
        }
        let gain = 10f64.powf(fin(p.f("outputGain"), -3.0).clamp(-60.0, 24.0) / 20.0);
        for (k, fr) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            for (c, s) in fr.iter_mut().enumerate() {
                *s = k.checked_sub(lat).map_or(0.0, |src| (out[c][src] * gain) as f32);
            }
        }
    }
}

/// The order-`p` predictor of `x[a .. b)` by the covariance method over the rows none of whose
/// samples (`x[n − p ..= n]`) is `bad`, ridge-regularised.
fn covariance_lpc(x: &[f64], a: usize, b: usize, p: usize, bad: &dyn Fn(usize) -> bool) -> Vec<f64> {
    let mut m = vec![0.0f64; p * p];
    let mut v = vec![0.0f64; p];
    for n in a.max(p)..b.min(x.len()) {
        if (n - p..=n).any(bad) {
            continue;
        }
        // The upper triangle only (mirrored below: the same sums), half the
        // cost of Clip Fix's per-run fit.
        for i in 0..p {
            let xi = x[n - 1 - i];
            v[i] += xi * x[n];
            for j in i..p {
                m[i * p + j] += xi * x[n - 1 - j];
            }
        }
    }
    for i in 0..p {
        for j in 0..i {
            m[i * p + j] = m[j * p + i];
        }
    }
    let tr: f64 = (0..p).map(|i| m[i * p + i]).sum::<f64>() / p as f64;
    if tr <= 1e-30 {
        return vec![0.0; p];
    }
    for i in 0..p {
        m[i * p + i] += tr * 1e-9;
    }
    solve(m, v, p).unwrap_or_else(|| vec![0.0; p])
}

#[cfg(test)]
#[path = "tests_audio_restore.rs"]
mod tests;

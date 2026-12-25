//! Spectral dereverb: late
//! reverberation pulled down on the STFT of [`crate::audio_stft`], in pure Rust. Voice Isolation
//! renders its voice through it once and blends the two live (its Dereverb %).
//!
//! The late-reverb power of a bin is predicted from the (smoothed) power [`T_D_MS`] earlier,
//! decayed over that time by the band's reverberation time: `late(j) = e^(−2Δ·T_d) · S(j − N_d)`
//! with `Δ = 3·ln 10 / T60`. The gain is `max(1 − κ · late / S, floor)`, smoothed over time, and
//! the same gain goes to every channel (the stereo image holds). T60 is estimated blind per band
//! from the input's free-decay regions ([`band_t60`]): straight-line falls of the band's level in
//! dB over [`WINDOW_S`], above the band's floor, the median over the input. A band with too few of
//! them gets no suppression, so a dry recording passes (nearly) unchanged.
//!
//! Frames sit on the STFT's absolute grid (`origin`), so the same input at the same origin always
//! gives the same output.

use crate::audio_stft::Stft;

/// The prediction delay (ms): reverberation older than this is "late".
pub const T_D_MS: f64 = 50.0;
/// The window a free decay is fitted over (seconds).
pub const WINDOW_S: f64 = 0.15;
/// Band edges (Hz); the last band runs to Nyquist.
pub const BAND_EDGES: [f64; 7] = [0.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0];
/// The T60 estimates a band needs before it is suppressed.
const MIN_DECAYS: usize = 3;
/// The range a T60 estimate is clamped to (seconds).
const T60_RANGE: (f64, f64) = (0.1, 5.0);
/// The power smoothing the T60 estimate runs on.
const EST_SMOOTH: f64 = 0.6;

/// The dereverb's settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Over-subtraction κ.
    pub kappa: f64,
    /// The lowest gain (dB, ≤ 0).
    pub floor_db: f64,
    /// Power smoothing per frame (0 … 1).
    pub power_smooth: f64,
    /// Gain smoothing per frame (0 … 1).
    pub gain_smooth: f64,
    /// Bins each side the delayed power is averaged over (the late tail is smooth in frequency).
    pub freq_smooth: usize,
    /// A known reverberation time (seconds) for every band instead of the blind estimate.
    pub t60: Option<f64>,
}

impl Default for Settings {
    fn default() -> Settings {
        // Tuned on speech in the procedural Hall (+6.2 dB direct-to-reverberant, the dry voice within 0.01 dB).
        Settings { kappa: 2.0, floor_db: -24.0, power_smooth: 0.9, gain_smooth: 0.4, freq_smooth: 0, t60: None }
    }
}

/// The STFT the dereverb runs on at `rate`: 1024 / hop 256 at 48 kHz, scaled with the rate.
pub fn stft(rate: u32) -> Stft {
    let size = ((1024.0 * f64::from(rate.max(1)) / 48_000.0).round() as usize).next_multiple_of(4).max(256);
    Stft::new(size, size / 4)
}

/// Per-frame gains of one span: frame `first + i` gets `gains[i]` (one per bin).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gains {
    pub first: i64,
    pub gains: Vec<Vec<f32>>,
    /// The T60 (seconds) each band was given (`None`: no suppression there).
    pub t60: Vec<Option<f64>>,
}

/// The band index of each bin of `st` at `rate`.
fn bin_bands(st: &Stft, rate: u32) -> Vec<usize> {
    let hz = f64::from(rate.max(1)) / st.size() as f64;
    (0..st.bins()).map(|k| BAND_EDGES.iter().rposition(|e| k as f64 * hz >= *e).unwrap_or(0)).collect()
}

/// The power of each frame's bins over `channels` (each one's frames from the same grid),
/// recursively smoothed over time.
fn smoothed_power(frames: &[crate::audio_stft::Frames], smooth: f64) -> Vec<Vec<f64>> {
    let Some(first) = frames.first() else { return vec![] };
    let n = first.bins.len();
    let a = smooth.clamp(0.0, 0.999);
    let mut out: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut prev: Option<Vec<f64>> = None;
    for j in 0..n {
        let bins = first.bins.get(j).map_or(0, Vec::len);
        let mut p = vec![0.0f64; bins];
        for f in frames {
            if let Some(b) = f.bins.get(j) {
                for (o, c) in p.iter_mut().zip(b) {
                    *o += c.norm_sqr();
                }
            }
        }
        let ch = frames.len().max(1) as f64;
        p.iter_mut().for_each(|v| *v /= ch);
        if let Some(q) = &prev {
            for (v, w) in p.iter_mut().zip(q) {
                *v = a * w + (1.0 - a) * *v;
            }
        }
        prev = Some(p.clone());
        out.push(p);
    }
    out
}

/// The T60 (seconds) of each band of `power` (frames × bins, `hop` samples apart at `rate`; bin
/// `k` in band `bands[k]`), estimated from its free decays (see the module docs); `None` where
/// fewer than three were found.
pub fn band_t60(power: &[Vec<f64>], bands: &[usize], hop: usize, rate: u32) -> Vec<Option<f64>> {
    let n_bands = BAND_EDGES.len();
    let hop_s = hop.max(1) as f64 / f64::from(rate.max(1));
    let w = ((WINDOW_S / hop_s).round() as usize).max(6);
    let step = (w / 3).max(1);
    (0..n_bands)
        .map(|b| {
            let level: Vec<f64> = power
                .iter()
                .map(|fr| {
                    let e: f64 = fr.iter().zip(bands).filter(|(_, bb)| **bb == b).map(|(v, _)| *v).sum();
                    10.0 * (e + 1e-30).log10()
                })
                .collect();
            let peak = level.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !peak.is_finite() || peak < -250.0 {
                return None;
            }
            let floor = peak - 55.0;
            let mut t60s = vec![];
            let mut s = 0;
            while s + w <= level.len() {
                if let Some(slope) = decay_slope(&level[s..s + w], floor) {
                    let t = -60.0 / slope * hop_s;
                    t60s.push(t.clamp(T60_RANGE.0, T60_RANGE.1));
                }
                s += step;
            }
            if t60s.len() < MIN_DECAYS {
                return None;
            }
            t60s.sort_by(f64::total_cmp);
            t60s.get(t60s.len() / 2).copied()
        })
        .collect()
}

/// The slope (dB per frame, < 0) of `l` when it is a free decay: every frame above `floor`, a
/// least-squares line falling at least 3 dB over the window with a residual of at most 1.5 dB.
fn decay_slope(l: &[f64], floor: f64) -> Option<f64> {
    if l.len() < 2 || l.iter().any(|v| *v < floor) {
        return None;
    }
    let n = l.len() as f64;
    let mx = (n - 1.0) / 2.0;
    let my = l.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (i, y) in l.iter().enumerate() {
        let dx = i as f64 - mx;
        sxy += dx * (y - my);
        sxx += dx * dx;
    }
    let m = sxy / sxx;
    let drop = -m * (n - 1.0);
    if !(m < 0.0 && drop >= 3.0) {
        return None;
    }
    let res = (l.iter().enumerate().map(|(i, y)| (y - (my + m * (i as f64 - mx))).powi(2)).sum::<f64>() / n).sqrt();
    (res <= 1.5).then_some(m)
}

/// The dereverb gains of `channels` (one slice per channel, sample 0 at domain sample `origin`) at
/// `rate`.
pub fn gains(channels: &[&[f64]], rate: u32, origin: i64, s: &Settings) -> Gains {
    let st = stft(rate);
    let frames: Vec<_> = channels.iter().map(|c| st.analyse(c, origin)).collect();
    let first = frames.first().map_or(0, |f| f.first);
    let power = smoothed_power(&frames, s.power_smooth);
    let bands = bin_bands(&st, rate);
    let t60 = match s.t60.filter(|t| t.is_finite() && *t > 0.0) {
        Some(t) => vec![Some(t); BAND_EDGES.len()],
        // Estimated on lightly smoothed power: a heavier smoother's own fall reads as a decay.
        None => band_t60(&smoothed_power(&frames, EST_SMOOTH), &bands, st.hop(), rate),
    };
    let hop_s = st.hop() as f64 / f64::from(rate.max(1));
    let nd = ((T_D_MS / 1000.0 / hop_s).round() as usize).max(1);
    let td = nd as f64 * hop_s;
    // e^(−2Δ·T_d) per band (0: no suppression).
    let decay: Vec<f64> = t60.iter().map(|t| t.map_or(0.0, |t| (-2.0 * 3.0 * std::f64::consts::LN_10 / t * td).exp())).collect();
    let floor = 10f64.powf(s.floor_db.min(0.0) / 20.0);
    let gs = s.gain_smooth.clamp(0.0, 0.999);
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(power.len());
    let mut prev: Vec<f64> = vec![1.0; st.bins()];
    for (j, p) in power.iter().enumerate() {
        let back = j.checked_sub(nd).and_then(|i| power.get(i)).map(|q| spread(q, s.freq_smooth));
        let mut g = Vec::with_capacity(p.len());
        for (k, v) in p.iter().enumerate() {
            let d = bands.get(k).and_then(|b| decay.get(*b)).copied().unwrap_or(0.0);
            let late = back.as_ref().and_then(|q| q.get(k)).map_or(0.0, |q| d * q);
            let raw = if *v > 1e-30 { (1.0 - s.kappa * late / v).max(floor) } else { 1.0 };
            let pv = prev.get(k).copied().unwrap_or(1.0);
            let sm = gs * pv + (1.0 - gs) * raw;
            if let Some(x) = prev.get_mut(k) {
                *x = sm;
            }
            g.push(sm.clamp(floor, 1.0) as f32);
        }
        out.push(g);
    }
    Gains { first, gains: out, t60 }
}

/// `x` (sample 0 at domain sample `origin`) with `g` applied (frames off `g`'s span pass as they
/// are), at `rate`.
pub fn apply(g: &Gains, x: &[f64], rate: u32, origin: i64) -> Vec<f64> {
    let st = stft(rate);
    let mut f = st.analyse(x, origin);
    for (i, b) in f.bins.iter_mut().enumerate() {
        let j = f.first + i as i64;
        let Some(gr) = usize::try_from(j - g.first).ok().and_then(|r| g.gains.get(r)) else { continue };
        for (c, gk) in b.iter_mut().zip(gr) {
            *c *= f64::from(*gk);
        }
    }
    st.synthesise(&f, origin, x.len())
}

/// Interleaved `x` (`channels` channels at `rate`, sample 0 at domain frame `origin`) dereverbed
/// with the default [`Settings`].
pub fn dereverb_interleaved(x: &[f32], channels: usize, rate: u32, origin: i64) -> Vec<f32> {
    let ch = channels.max(1);
    let split: Vec<Vec<f64>> = (0..ch).map(|c| x.iter().skip(c).step_by(ch).map(|v| if v.is_finite() { f64::from(*v) } else { 0.0 }).collect()).collect();
    let refs: Vec<&[f64]> = split.iter().map(Vec::as_slice).collect();
    let g = gains(&refs, rate, origin, &Settings::default());
    let mut out = vec![0.0f32; x.len()];
    for (c, s) in split.iter().enumerate() {
        let y = apply(&g, s, rate, origin);
        for (o, v) in out.iter_mut().skip(c).step_by(ch).zip(y) {
            *o = v as f32;
        }
    }
    out
}

/// `p` averaged over `w` bins each side (fewer at the edges).
fn spread(p: &[f64], w: usize) -> Vec<f64> {
    if w == 0 {
        return p.to_vec();
    }
    let mut pre = Vec::with_capacity(p.len() + 1);
    pre.push(0.0f64);
    for v in p {
        pre.push(pre.last().copied().unwrap_or(0.0) + v);
    }
    (0..p.len())
        .map(|k| {
            let (a, b) = (k.saturating_sub(w), (k + w + 1).min(p.len()));
            let sum = pre.get(b).copied().unwrap_or(0.0) - pre.get(a).copied().unwrap_or(0.0);
            sum / (b - a).max(1) as f64
        })
        .collect()
}

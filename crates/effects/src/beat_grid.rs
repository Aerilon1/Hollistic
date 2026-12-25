//! Detect Beats: the tempo, the beats and the
//! downbeats of a sound, from the audio feature cache's onset envelope ([`crate::audio_feat`]),
//! with no model.
//!
//! - **The envelope** ([`envelope`]): per hop of the cache's [`Layout`], the `onset` value, the
//!   positive flux of the low bands (the kick: bands below [`LOW_HZ`]) and the mid bands
//!   ([`MID_HZ`], the chords).
//! - **Tempo** ([`period`]): the autocorrelation of the onset envelope; each lag in
//!   [`Opts::min_bpm`]…[`Opts::max_bpm`] is scored with its multiples (a comb: 1, ½, ⅓, ¼, so a
//!   lag that explains the whole pulse wins over a faster one that only some beats repeat) and a
//!   log-normal prior of one octave around 120 bpm (which of half / double the tempo).
//! - **Beats** ([`track`]): dynamic programming over the smoothed envelope (a beat's score is its
//!   onset plus the best earlier beat's score less `TIGHTNESS × ln²(gap / period)`), the last beat
//!   the last strong peak of that score, traced back; quiet beats at either end are dropped and
//!   each beat moves to the onset peak next to it (a parabola through three hops).
//! - **Octave**: when the points half-way between the beats are nearly as strong as the beats
//!   ([`OCTAVE_RATIO`]) and twice the tempo is still in range, the tempo doubles.
//! - **Steady tempo**: when a straight line fits the beats (rms under [`STEADY_RMS_S`]), they are
//!   put on it, gaps filled, and the bpm is its slope (exact to well under 0.1 % over a minute);
//!   otherwise the beats stay where the onsets are and the bpm is 60 / the median gap.
//! - **Downbeats** ([`downbeat_phase`]): of the `beats_per_bar` phases, the one whose beats start
//!   the most harmonic change (the mid bands' mean over a beat against the beat before) plus half
//!   the most low-band attack.
//!
//! Times are source seconds of the analysed file, plus [`ONSET_LEAD_S`] (the onset peaks that
//! much before the attack: the analysis window is centred on its hop).

use crate::audio_feat::{FeatCache, FeatKey, Fetch, Layout};

/// The default slowest tempo (bpm).
pub const MIN_BPM: f64 = 60.0;
/// The default fastest tempo (bpm).
pub const MAX_BPM: f64 = 200.0;
/// The tempo prior's centre (bpm) and width (octaves).
const PRIOR_BPM: f64 = 120.0;
const PRIOR_OCTAVES: f64 = 1.0;
/// The bands below this (Hz, upper edge) are the low (kick) bands.
pub const LOW_HZ: f64 = 200.0;
/// The mid (chord) bands: lower edge from, upper edge up to (Hz).
pub const MID_HZ: [f64; 2] = [200.0, 2500.0];
/// The dynamic programme's penalty weight on a gap off the period (librosa's default).
const TIGHTNESS: f64 = 100.0;
/// Half-way points this strong against the beats double the tempo.
pub const OCTAVE_RATIO: f64 = 0.7;
/// A line through the beats closer than this (rms, s) is a steady tempo.
pub const STEADY_RMS_S: f64 = 0.02;
/// How much the onset envelope peaks before the attack (s): 1.7-2.7 ms on the beat beds' kicks.
pub const ONSET_LEAD_S: f64 = 0.002;
/// Beats at the ends weaker than this part of the beats' rms strength are dropped.
const TRIM: f64 = 0.5;
/// Hops either side of a beat its onset peak is looked for in.
const PEAK_HOPS: i64 = 2;
/// The longest envelope (hops): about 6 h at the default hop.
pub const MAX_HOPS: usize = 1 << 21;

/// What [`detect`] looks for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    pub min_bpm: f64,
    pub max_bpm: f64,
    /// Beats per bar (the downbeat every this many beats), 1…16.
    pub beats_per_bar: u32,
}

impl Default for Opts {
    fn default() -> Self {
        Opts { min_bpm: MIN_BPM, max_bpm: MAX_BPM, beats_per_bar: 4 }
    }
}

/// The onset envelope of a span of a source, hop by hop.
#[derive(Clone, Debug, PartialEq)]
pub struct Envelope {
    pub layout: Layout,
    /// The absolute hop number of the first value (source time = [`Layout::hop_time`]).
    pub first: i64,
    pub onset: Vec<f32>,
    /// The low bands' positive flux (dB units, summed).
    pub low: Vec<f32>,
    /// The mid bands, `mid_bands` values per hop.
    pub mid: Vec<f32>,
    pub mid_bands: usize,
}

impl Envelope {
    pub fn len(&self) -> usize {
        self.onset.len()
    }
    pub fn is_empty(&self) -> bool {
        self.onset.is_empty()
    }
    /// The source time (s) of fractional hop `h` of the envelope (0 = its first),
    /// plus [`ONSET_LEAD_S`] (never before 0).
    pub fn time(&self, h: f64) -> f64 {
        ((self.first as f64 + h + 0.5) * self.layout.hop_s() + ONSET_LEAD_S).max(0.0)
    }
}

/// The envelope of `span` (source seconds) of the source `key` / `fetch` names, read through
/// `cache`. `keep_going(fraction done)` is asked every chunk; `false` (or a failed fetch) gives
/// `None`, as does a span over [`MAX_HOPS`].
pub fn envelope(cache: &FeatCache, key: &FeatKey, span: [f64; 2], fetch: &Fetch, keep_going: &dyn Fn(f64) -> bool) -> Option<Envelope> {
    let l = key.layout;
    let (a, b) = (span[0].min(span[1]).max(0.0), span[0].max(span[1]));
    if !(a.is_finite() && b.is_finite()) || b > 1e7 {
        return None;
    }
    let hs = l.hop_s();
    let k0 = (a / hs - 0.5).ceil() as i64;
    let k1 = (b / hs - 0.5).floor() as i64;
    let edges = l.edges();
    let low: Vec<usize> = (0..l.bands as usize).filter(|&i| edges[i + 1] <= LOW_HZ).collect();
    let low = if low.is_empty() { vec![0] } else { low };
    let mid: Vec<usize> = (0..l.bands as usize).filter(|&i| edges[i] >= MID_HZ[0] && edges[i + 1] <= MID_HZ[1]).collect();
    let n = (k1 - k0 + 1).max(0) as usize;
    if n > MAX_HOPS {
        return None;
    }
    let mut env = Envelope {
        layout: l,
        first: k0,
        onset: Vec::with_capacity(n),
        low: Vec::with_capacity(n),
        mid: Vec::with_capacity(n * mid.len()),
        mid_bands: mid.len(),
    };
    let mut prev = cache.hop(key, k0 - 1, fetch)?.bands;
    for (i, k) in (k0..=k1).enumerate() {
        if i % 1024 == 0 && !keep_going(i as f64 / n.max(1) as f64) {
            return None;
        }
        let f = cache.hop(key, k, fetch)?;
        env.onset.push(f.onset);
        env.low.push(low.iter().map(|&b| (f.bands.get(b).copied().unwrap_or(0.0) - prev.get(b).copied().unwrap_or(0.0)).max(0.0)).sum());
        env.mid.extend(mid.iter().map(|&b| f.bands.get(b).copied().unwrap_or(0.0)));
        prev = f.bands;
    }
    Some(env)
}

/// A detected beat grid.
#[derive(Clone, Debug, PartialEq)]
pub struct Grid {
    pub bpm: f64,
    /// The beats (source seconds, [`Envelope::time`]), in order.
    pub beats: Vec<f64>,
    /// Beat `phase` is the first downbeat: beat `i` is one when `(i − phase) % beats_per_bar == 0`.
    pub phase: usize,
    pub beats_per_bar: u32,
    /// The beats are on a straight line (a steady tempo).
    pub steady: bool,
}

impl Grid {
    /// Beat `i`'s bar (1 = the bar of the first downbeat; 0 = a pickup before it) and its beat
    /// in the bar (1 = the downbeat).
    pub fn bar_beat(&self, i: usize) -> (i64, u32) {
        let n = i64::from(self.beats_per_bar.max(1));
        let pos = i as i64 - self.phase as i64;
        (pos.div_euclid(n) + 1, pos.rem_euclid(n) as u32 + 1)
    }
    pub fn is_downbeat(&self, i: usize) -> bool {
        self.bar_beat(i).1 == 1
    }
}

/// The beat grid of `env` (`None`: too short for two beats at the slowest tempo, silent, or no
/// beat found).
pub fn detect(env: &Envelope, o: &Opts) -> Option<Grid> {
    let hs = env.layout.hop_s();
    let (lo, hi) = (o.min_bpm.min(o.max_bpm).clamp(20.0, 400.0), o.max_bpm.max(o.min_bpm).clamp(20.0, 400.0));
    let mut p = period(&env.onset, hs, lo, hi)?;
    let mut beats = track(&env.onset, p);
    // Twice the tempo when the half-way points are nearly as strong as the beats.
    if 60.0 / (p / 2.0 * hs) <= hi + 1e-9 && beats.len() >= 4 {
        let (on, off) = on_off(&env.onset, &beats);
        if on > 0.0 && off >= OCTAVE_RATIO * on {
            p /= 2.0;
            beats = track(&env.onset, p);
        }
    }
    if beats.len() < 2 {
        return None;
    }
    let mut hops: Vec<f64> = beats.iter().map(|&k| refine(&env.onset, k)).collect();
    let (steady, bpm) = match line(&hops, p) {
        Some((a, b, n0, n1, rms)) if rms * hs < STEADY_RMS_S => {
            // On the line, gaps filled, and on along it while its beats stay strong (the first
            // and last beats of a song can lose the dynamic programme's trace).
            let at = |n: i64| a + b * n as f64;
            let thr = TRIM * strength_rms(&env.onset, &beats);
            let more = |h: f64| h >= -1.0 && h <= env.len() as f64 - 0.5 && peak_near(&env.onset, h).1 >= thr;
            let (mut first, mut last) = (n0, n1);
            while more(at(first - 1)) {
                first -= 1;
            }
            while more(at(last + 1)) {
                last += 1;
            }
            hops = (first..=last).map(at).collect();
            (true, 60.0 / (b * hs))
        }
        _ => {
            let mut gaps: Vec<f64> = hops.windows(2).map(|w| w[1] - w[0]).collect();
            gaps.sort_by(f64::total_cmp);
            (false, 60.0 / (gaps.get(gaps.len() / 2).copied().unwrap_or(p) * hs))
        }
    };
    if hops.len() < 2 || !bpm.is_finite() {
        return None;
    }
    let n = o.beats_per_bar.clamp(1, 16);
    let phase = downbeat_phase(env, &hops, n as usize);
    Some(Grid { bpm, beats: hops.iter().map(|&h| env.time(h)).collect(), phase, beats_per_bar: n, steady })
}

/// The beat period (hops, fractional) of onset envelope `x` at `hop_s` seconds per hop, between
/// `lo` and `hi` bpm (module docs). `None`: under two periods at `lo` long, or flat.
pub fn period(x: &[f32], hop_s: f64, lo: f64, hi: f64) -> Option<f64> {
    let n = x.len();
    let (lmin, lmax) = (60.0 / (hi * hop_s), 60.0 / (lo * hop_s));
    if !(lmin.is_finite() && lmax.is_finite()) || lmin < 1.0 || (n as f64) < 2.0 * lmax + 2.0 {
        return None;
    }
    let mean = x.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
    let d: Vec<f64> = x.iter().map(|&v| f64::from(v) - mean).collect();
    let max_lag = ((4.0 * lmax).ceil() as usize + 2).min(n - 1);
    let r: Vec<f64> = (0..=max_lag).map(|l| d.iter().zip(&d[l..]).map(|(a, b)| a * b).sum::<f64>() / (n - l) as f64).collect();
    if r[0] <= 1e-12 {
        return None;
    }
    // The strongest correlation within ±m/2 of m × lag (the m-th multiple drifts m times as far).
    let near = |c: f64, m: usize| {
        let (c, h) = (c.round() as i64, (m / 2) as i64);
        (c - h..=c + h).filter(|&j| j >= 0 && (j as usize) <= max_lag).map(|j| r[j as usize]).fold(None, |a: Option<f64>, v| Some(a.map_or(v, |a| a.max(v))))
    };
    let mut best: Option<(usize, f64)> = None;
    for l in (lmin.floor() as usize).max(1)..=(lmax.ceil() as usize).min(max_lag) {
        let bpm = 60.0 / (l as f64 * hop_s);
        if bpm < lo - 1e-9 || bpm > hi + 1e-9 {
            continue;
        }
        let (mut s, mut w) = (0.0, 0.0);
        for m in 1..=4usize {
            if let Some(v) = near((l * m) as f64, m) {
                s += v / m as f64;
                w += 1.0 / m as f64;
            }
        }
        let prior = (-0.5 * ((bpm / PRIOR_BPM).log2() / PRIOR_OCTAVES).powi(2)).exp();
        let score = if w > 0.0 { s / w * prior } else { f64::NEG_INFINITY };
        if best.is_none_or(|(_, b)| score > b) {
            best = Some((l, score));
        }
    }
    let (l, score) = best?;
    if score <= 0.0 {
        return None;
    }
    // The lag's own peak, to a fraction of a hop.
    let (a, b, c) = (r[l - 1], r[l], r.get(l + 1).copied().unwrap_or(r[l]));
    let den = a - 2.0 * b + c;
    let delta = if den < 0.0 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
    Some(l as f64 + delta)
}

/// The beats (hop indices) of onset envelope `x` at beat `period` hops (module docs).
pub fn track(x: &[f32], period: f64) -> Vec<usize> {
    let n = x.len();
    if n == 0 || !(period.is_finite() && period >= 1.0) {
        return vec![];
    }
    // Smoothed (a Gaussian of period / 32) and scaled to unit deviation.
    let sigma = (period / 32.0).max(0.5);
    let half = (3.0 * sigma).ceil() as i64;
    let kernel: Vec<f64> = (-half..=half).map(|i| (-0.5 * (i as f64 / sigma).powi(2)).exp()).collect();
    let ks: f64 = kernel.iter().sum();
    let mut local: Vec<f64> = (0..n as i64)
        .map(|k| {
            let at = |i: i64| if i < 0 { 0.0 } else { x.get(i as usize).map_or(0.0, |&v| f64::from(v)) };
            kernel.iter().enumerate().map(|(j, w)| w * at(k + j as i64 - half)).sum::<f64>() / ks
        })
        .collect();
    let sd = (local.iter().map(|v| v * v).sum::<f64>() / n as f64).sqrt();
    if sd <= 1e-12 {
        return vec![];
    }
    local.iter_mut().for_each(|v| *v /= sd);
    let (near, far) = ((period / 2.0).round().max(1.0) as usize, (2.0 * period).round() as usize);
    let mut score = vec![0.0f64; n];
    let mut back: Vec<Option<usize>> = vec![None; n];
    for k in 0..n {
        let mut best: Option<(usize, f64)> = None;
        for p in k.saturating_sub(far)..(k + 1).saturating_sub(near) {
            let v = score[p] - TIGHTNESS * ((k - p) as f64 / period).ln().powi(2);
            if best.is_none_or(|(_, b)| v > b) {
                best = Some((p, v));
            }
        }
        match best {
            Some((p, v)) if v > 0.0 => {
                score[k] = local[k] + v;
                back[k] = Some(p);
            }
            _ => score[k] = local[k],
        }
    }
    // The last beat: the last peak of the score at least half the peaks' median.
    let peaks: Vec<usize> = (0..n).filter(|&k| (k == 0 || score[k] > score[k - 1]) && (k + 1 == n || score[k] >= score[k + 1])).collect();
    let mut vals: Vec<f64> = peaks.iter().map(|&k| score[k]).collect();
    vals.sort_by(f64::total_cmp);
    let Some(&med) = vals.get(vals.len() / 2) else { return vec![] };
    let Some(&last) = peaks.iter().rev().find(|&&k| score[k] >= 0.5 * med) else { return vec![] };
    let mut beats = vec![last];
    while let Some(p) = beats.last().and_then(|&k| back[k]) {
        beats.push(p);
    }
    beats.reverse();
    // Drop the quiet beats at either end.
    let strength: Vec<f64> = beats.iter().map(|&k| peak_near(x, k as f64).1).collect();
    let thr = TRIM * strength_rms(x, &beats);
    let a = strength.iter().position(|&s| s >= thr).unwrap_or(beats.len());
    let b = strength.iter().rposition(|&s| s >= thr).map_or(a, |i| i + 1);
    beats.get(a..b.max(a)).map(<[usize]>::to_vec).unwrap_or_default()
}

/// The rms of the beats' onset strengths ([`peak_near`]).
fn strength_rms(x: &[f32], beats: &[usize]) -> f64 {
    (beats.iter().map(|&k| peak_near(x, k as f64).1.max(0.0).powi(2)).sum::<f64>() / beats.len().max(1) as f64).sqrt()
}

/// The strongest hop within [`PEAK_HOPS`] of `h` and its value.
fn peak_near(x: &[f32], h: f64) -> (i64, f64) {
    let c = h.round() as i64;
    (c - PEAK_HOPS..=c + PEAK_HOPS)
        .filter(|&j| j >= 0 && (j as usize) < x.len())
        .map(|j| (j, f64::from(x[j as usize])))
        .fold((c, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
}

/// Beat `k` moved to its onset peak, to a fraction of a hop.
fn refine(x: &[f32], k: usize) -> f64 {
    let (j, v) = peak_near(x, k as f64);
    if !v.is_finite() || j <= 0 || j as usize + 1 >= x.len() {
        return j as f64;
    }
    let (a, b, c) = (f64::from(x[j as usize - 1]), v, f64::from(x[j as usize + 1]));
    let den = a - 2.0 * b + c;
    if den < 0.0 { j as f64 + (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { j as f64 }
}

/// The beats' mean onset strength and the half-way points'.
fn on_off(x: &[f32], beats: &[usize]) -> (f64, f64) {
    let on = beats.iter().map(|&k| peak_near(x, k as f64).1).sum::<f64>() / beats.len().max(1) as f64;
    let mids: Vec<f64> = beats.windows(2).map(|w| peak_near(x, (w[0] + w[1]) as f64 / 2.0).1).collect();
    (on, mids.iter().sum::<f64>() / mids.len().max(1) as f64)
}

/// The least-squares line `h = a + b·n` through the beats (each given its beat number `n` from
/// the median gap, near `period`): `(a, b, first n, last n, rms residual in hops)`. `None`: fewer
/// than 4 beats or two on one number.
fn line(hops: &[f64], period: f64) -> Option<(f64, f64, i64, i64, f64)> {
    if hops.len() < 4 {
        return None;
    }
    let mut gaps: Vec<f64> = hops.windows(2).map(|w| w[1] - w[0]).collect();
    gaps.sort_by(f64::total_cmp);
    let g = gaps.get(gaps.len() / 2).copied().filter(|g| *g > 0.0).unwrap_or(period);
    // Numbered gap by gap (a beat number from `(h − first) / g` drifts by the
    // median gap's error once per beat: a long song's numbers skipped and it was never steady).
    let mut ns: Vec<i64> = vec![0];
    for w in hops.windows(2) {
        let step = ((w[1] - w[0]) / g).round() as i64;
        if step < 1 {
            return None;
        }
        ns.push(ns.last().copied().unwrap_or(0) + step);
    }
    let m = hops.len() as f64;
    let (sx, sy) = (ns.iter().map(|&n| n as f64).sum::<f64>(), hops.iter().sum::<f64>());
    let (sxx, sxy) = (ns.iter().map(|&n| (n * n) as f64).sum::<f64>(), ns.iter().zip(hops).map(|(&n, h)| n as f64 * h).sum::<f64>());
    let den = m * sxx - sx * sx;
    if den.abs() < 1e-12 {
        return None;
    }
    let b = (m * sxy - sx * sy) / den;
    let a = (sy - b * sx) / m;
    let rms = (ns.iter().zip(hops).map(|(&n, h)| (h - a - b * n as f64).powi(2)).sum::<f64>() / m).sqrt();
    (b > 0.0).then_some((a, b, ns[0], *ns.last()?, rms))
}

/// Which of the `n` phases of `beats` (fractional hops) holds the downbeats (module docs).
pub fn downbeat_phase(env: &Envelope, beats: &[f64], n: usize) -> usize {
    if n <= 1 || beats.len() < 2 {
        return 0;
    }
    let nb = env.mid_bands;
    let len = env.len();
    let gap = (beats[beats.len() - 1] - beats[0]) / (beats.len() - 1) as f64;
    // The mid bands' mean over each beat.
    let means: Vec<Vec<f64>> = beats
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let end = beats.get(i + 1).copied().unwrap_or(h + gap);
            let (a, b) = (h.round().max(0.0) as usize, (end.round().max(0.0) as usize).min(len));
            let mut m = vec![0.0f64; nb];
            for k in a..b.max(a) {
                for (j, v) in m.iter_mut().enumerate() {
                    *v += f64::from(env.mid.get(k * nb + j).copied().unwrap_or(0.0));
                }
            }
            let c = (b.max(a) - a).max(1) as f64;
            m.iter_mut().for_each(|v| *v /= c);
            m
        })
        .collect();
    let change: Vec<f64> = (0..beats.len()).map(|i| if i == 0 { 0.0 } else { means[i].iter().zip(&means[i - 1]).map(|(a, b)| (a - b).abs()).sum() }).collect();
    let kick: Vec<f64> = beats.iter().map(|&h| peak_near(&env.low, h).1.max(0.0)).collect();
    let avg = |v: &[f64], from: usize| {
        let s: Vec<f64> = v.iter().skip(from).copied().collect();
        s.iter().sum::<f64>() / s.len().max(1) as f64
    };
    let (ca, ka) = (avg(&change, 1).max(1e-9), avg(&kick, 0).max(1e-9));
    let phase_mean = |v: &[f64], p: usize, from: usize| {
        let s: Vec<f64> = v.iter().enumerate().filter(|(i, _)| *i >= from && i % n == p).map(|(_, x)| *x).collect();
        s.iter().sum::<f64>() / s.len().max(1) as f64
    };
    (0..n)
        .map(|p| (p, phase_mean(&change, p, 1) / ca + 0.5 * phase_mean(&kick, p, 0) / ka))
        .fold((0, f64::NEG_INFINITY), |a, b| if b.1 > a.1 { b } else { a })
        .0
}

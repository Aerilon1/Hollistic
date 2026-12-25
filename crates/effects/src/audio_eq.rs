//! Effect ▸ Audio ▸ **EQ** (`ec.audio.eq`), a rack effect ([`crate::audio_rack`]):
//! eight fixed band slots (a band is "added" by enabling a free slot), Output Gain and Auto Gain.
//! Upstream's Parametric EQ and High-Low Pass stay as they are (decision D-B1).
//!
//! - Band types (append-only popup, the index is stored): Low Cut, High Cut (Butterworth cascades
//!   of the slope's order, 6 … 48 dB/oct; 6 dB/oct is one first-order stage), Low Shelf, High Shelf,
//!   Bell, Notch, Band Pass (0 dB at the centre, then the band's gain as a level) and Tilt (a high
//!   shelf of the band's gain, lowered by half of it: the low end sits at −gain/2, the top at
//!   +gain/2 and the frequency at 0 dB). Every filter is the trapezoidal SVF, so automating a band
//!   moves smoothly.
//! - Auto Gain is a static compensation from the parameters, never from the audio: minus the
//!   K-weighted mean of the bands' response in dB over 20 Hz – 20 kHz on a log grid
//!   ([`auto_gain_db`]), computed per automation step and ramped between steps, so it is
//!   deterministic and block-independent.
//! - [`response_db`] is the summed curve (bands, Output Gain, Auto Gain) the response graph draws;
//!   it is the filters' exact magnitude (`audio_dsp`'s `magnitude`), not an approximation.
//! - [`PRESETS`] is the static preset table (`audio.eqPreset` applies one; the looks library adopts
//!   them later).
//!
//! All parameter ids are flat (`band2Gain`, not `band2/gain`): the mixdown reads only an effect
//! group's direct properties.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::audio_dsp::{Butterworth, MAX_PREROLL, Ramp, Svf, SvfMode, butterworth_max_q, settle_seconds};
use crate::audio_rack::{Piece, RackEffect, Step, passthrough, pieces};
use crate::loudness::flush;
use crate::{EffectSpec, ParamSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.audio.eq";

/// Band slots.
pub const BANDS: usize = 8;

/// The `band<k>Type` popup (append-only from the first release: the index is stored).
pub const TYPES: [&str; 8] = ["Low Cut", "High Cut", "Low Shelf", "High Shelf", "Bell", "Notch", "Band Pass", "Tilt"];

/// The `band<k>Slope` popup (append-only; used by Low Cut and High Cut).
pub const SLOPES: [&str; 6] = ["6 dB/oct", "12 dB/oct", "18 dB/oct", "24 dB/oct", "36 dB/oct", "48 dB/oct"];

/// The Butterworth order of each [`SLOPES`] entry.
const SLOPE_ORDERS: [u32; 6] = [1, 2, 3, 4, 6, 8];

/// Ids of band `k` (0-based): enable, type, frequency (Hz), gain (dB), Q, slope.
pub const BAND_IDS: [[&str; 6]; BANDS] = [
    ["band1Enable", "band1Type", "band1Frequency", "band1Gain", "band1Q", "band1Slope"],
    ["band2Enable", "band2Type", "band2Frequency", "band2Gain", "band2Q", "band2Slope"],
    ["band3Enable", "band3Type", "band3Frequency", "band3Gain", "band3Q", "band3Slope"],
    ["band4Enable", "band4Type", "band4Frequency", "band4Gain", "band4Q", "band4Slope"],
    ["band5Enable", "band5Type", "band5Frequency", "band5Gain", "band5Q", "band5Slope"],
    ["band6Enable", "band6Type", "band6Frequency", "band6Gain", "band6Q", "band6Slope"],
    ["band7Enable", "band7Type", "band7Frequency", "band7Gain", "band7Q", "band7Slope"],
    ["band8Enable", "band8Type", "band8Frequency", "band8Gain", "band8Q", "band8Slope"],
];
const BAND_LABELS: [[&str; 6]; BANDS] = [
    ["Band 1", "Band 1 Type", "Band 1 Frequency (Hz)", "Band 1 Gain (dB)", "Band 1 Q", "Band 1 Slope"],
    ["Band 2", "Band 2 Type", "Band 2 Frequency (Hz)", "Band 2 Gain (dB)", "Band 2 Q", "Band 2 Slope"],
    ["Band 3", "Band 3 Type", "Band 3 Frequency (Hz)", "Band 3 Gain (dB)", "Band 3 Q", "Band 3 Slope"],
    ["Band 4", "Band 4 Type", "Band 4 Frequency (Hz)", "Band 4 Gain (dB)", "Band 4 Q", "Band 4 Slope"],
    ["Band 5", "Band 5 Type", "Band 5 Frequency (Hz)", "Band 5 Gain (dB)", "Band 5 Q", "Band 5 Slope"],
    ["Band 6", "Band 6 Type", "Band 6 Frequency (Hz)", "Band 6 Gain (dB)", "Band 6 Q", "Band 6 Slope"],
    ["Band 7", "Band 7 Type", "Band 7 Frequency (Hz)", "Band 7 Gain (dB)", "Band 7 Q", "Band 7 Slope"],
    ["Band 8", "Band 8 Type", "Band 8 Frequency (Hz)", "Band 8 Gain (dB)", "Band 8 Q", "Band 8 Slope"],
];

pub const OUTPUT_GAIN: &str = "outputGain";
pub const AUTO_GAIN: &str = "autoGain";

/// Index of a field in a [`BAND_IDS`] row.
pub const ENABLE: usize = 0;
pub const TYPE: usize = 1;
pub const FREQUENCY: usize = 2;
pub const GAIN: usize = 3;
pub const Q: usize = 4;
pub const SLOPE: usize = 5;

/// Frequency range of a band (Hz) and of the graph.
pub const MIN_FREQ: f64 = 10.0;
pub const MAX_FREQ: f64 = 22_000.0;
/// Gain range of a band and of Output Gain (dB).
pub const MAX_GAIN: f64 = 48.0;
/// Q range.
pub const MIN_Q: f64 = 0.025;
pub const MAX_Q: f64 = 100.0;

/// A band's response type ([`TYPES`] order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandType {
    LowCut,
    HighCut,
    LowShelf,
    HighShelf,
    Bell,
    Notch,
    BandPass,
    Tilt,
}

impl BandType {
    pub const ALL: [BandType; 8] =
        [BandType::LowCut, BandType::HighCut, BandType::LowShelf, BandType::HighShelf, BandType::Bell, BandType::Notch, BandType::BandPass, BandType::Tilt];

    /// The type of popup index `i` (an unknown index reads as Bell).
    pub fn from_index(i: u32) -> BandType {
        BandType::ALL.get(i as usize).copied().unwrap_or(BandType::Bell)
    }
    /// Its popup index.
    pub fn index(self) -> u32 {
        BandType::ALL.iter().position(|t| *t == self).unwrap_or(4) as u32
    }
    /// Low Cut and High Cut: a slope, no gain, no Q.
    pub fn is_cut(self) -> bool {
        matches!(self, BandType::LowCut | BandType::HighCut)
    }
    /// Does the band's gain change its response?
    pub fn has_gain(self) -> bool {
        !matches!(self, BandType::LowCut | BandType::HighCut | BandType::Notch)
    }
    /// Does the band's Q change its response?
    pub fn has_q(self) -> bool {
        !self.is_cut()
    }
}

/// Popup index of a slope given in dB/oct (6, 12, 18, 24, 36, 48); the nearest otherwise.
pub fn slope_index(db_per_oct: u32) -> u32 {
    let order = db_per_oct / 6;
    SLOPE_ORDERS.iter().enumerate().min_by_key(|(_, o)| o.abs_diff(order)).map_or(1, |(i, _)| i as u32)
}

/// The Butterworth order of slope popup index `i`.
fn slope_order(i: u32) -> u32 {
    SLOPE_ORDERS.get(i as usize).copied().unwrap_or(2)
}

#[inline]
fn fin(v: f64, default: f64) -> f64 {
    if v.is_finite() { v } else { default }
}

#[inline]
fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// A magnitude in dB, floored at −120 dB (a notch's centre is −∞).
#[inline]
fn lin_to_db(m: f64) -> f64 {
    20.0 * m.max(1e-6).log10()
}

/// A sample as `f64`, NaN and infinity read as silence.
#[inline]
fn sane(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

/// One enabled band's settings (sanitised).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub kind: BandType,
    pub freq: f64,
    pub gain: f64,
    pub q: f64,
    /// Butterworth order of a cut (1 … 8).
    pub order: u32,
}

impl Band {
    pub fn new(kind: BandType, freq: f64, gain: f64, q: f64, order: u32) -> Band {
        Band {
            kind,
            freq: fin(freq, 1000.0).clamp(MIN_FREQ, MAX_FREQ),
            gain: fin(gain, 0.0).clamp(-MAX_GAIN, MAX_GAIN),
            q: fin(q, std::f64::consts::FRAC_1_SQRT_2).clamp(MIN_Q, MAX_Q),
            order: order.clamp(1, 8),
        }
    }

    /// The flat level (dB) the band adds on top of its filter: Band Pass's gain, Tilt's −gain/2.
    pub fn level_db(&self) -> f64 {
        match self.kind {
            BandType::BandPass => self.gain,
            BandType::Tilt => -self.gain / 2.0,
            _ => 0.0,
        }
    }

    /// The SVF response of a non-cut band.
    fn mode(&self) -> SvfMode {
        match self.kind {
            BandType::LowShelf => SvfMode::LowShelf(self.gain),
            BandType::HighShelf | BandType::Tilt => SvfMode::HighShelf(self.gain),
            BandType::Notch => SvfMode::Notch,
            BandType::BandPass => SvfMode::BandPass,
            _ => SvfMode::Bell(self.gain),
        }
    }

    /// Seconds its filter needs to settle (the settle formula at its pole frequency and Q).
    pub fn settle(&self) -> f64 {
        // The shelves' and the bell's A (√ of the linear gain), as the SVF uses it.
        let a = 10f64.powf(self.gain / 40.0);
        match self.kind {
            BandType::LowCut | BandType::HighCut => settle_seconds(self.freq, butterworth_max_q(self.order)),
            BandType::Bell => settle_seconds(self.freq, self.q * a.max(1.0)),
            BandType::LowShelf => settle_seconds(self.freq / a.sqrt(), self.q),
            BandType::HighShelf | BandType::Tilt => settle_seconds(self.freq * a.sqrt(), self.q),
            BandType::Notch | BandType::BandPass => settle_seconds(self.freq, self.q),
        }
    }
}

/// Band `k` (0-based) of `p`, `None` when disabled.
pub fn band(p: &Params, k: usize) -> Option<Band> {
    let ids = BAND_IDS.get(k)?;
    if !p.b(ids[ENABLE]) {
        return None;
    }
    Some(Band::new(BandType::from_index(p.e(ids[TYPE])), p.f(ids[FREQUENCY]), p.f(ids[GAIN]), p.f(ids[Q]), slope_order(p.e(ids[SLOPE]))))
}

/// Band `k` in piece `pc`: frequency and Q move in log, gain linearly; enable, type and slope hold.
fn band_in(pc: &Piece, k: usize) -> Option<Band> {
    let ids = &BAND_IDS[k];
    let held = pc.held();
    if !held.b(ids[ENABLE]) {
        return None;
    }
    Some(Band::new(BandType::from_index(held.e(ids[TYPE])), pc.log(ids[FREQUENCY]), pc.lin(ids[GAIN]), pc.log(ids[Q]), slope_order(held.e(ids[SLOPE]))))
}

/// One channel's filter of a band.
#[derive(Clone, Debug)]
enum Stage {
    Cut(Butterworth),
    Svf(Svf),
}

impl Stage {
    fn new(b: &Band, sr: f64) -> Stage {
        match b.kind {
            BandType::LowCut => Stage::Cut(Butterworth::new(true, b.order, sr, b.freq)),
            BandType::HighCut => Stage::Cut(Butterworth::new(false, b.order, sr, b.freq)),
            _ => Stage::Svf(Svf::new(b.mode(), sr, b.freq, b.q)),
        }
    }
    /// New settings of the same type and order, keeping the state.
    fn set(&mut self, b: &Band, sr: f64) {
        match self {
            Stage::Cut(c) => c.set(sr, b.freq),
            Stage::Svf(s) => s.set(b.mode(), sr, b.freq, b.q),
        }
    }
    #[inline]
    fn tick(&mut self, x: f64) -> f64 {
        match self {
            Stage::Cut(c) => c.tick(x),
            Stage::Svf(s) => s.tick(x),
        }
    }
    fn magnitude(&self, f: f64, sr: f64) -> f64 {
        match self {
            Stage::Cut(c) => c.magnitude(f, sr),
            Stage::Svf(s) => s.magnitude(f, sr),
        }
    }
}

/// A running band: its type and order (a change rebuilds the filters) and one stage per channel.
struct Running {
    kind: BandType,
    order: u32,
    ch: [Stage; 2],
}

fn rate_of(rate: u32) -> f64 {
    if rate > 0 { f64::from(rate) } else { 48_000.0 }
}

/// The enabled bands' summed response in dB at `freqs` (with Band Pass / Tilt levels; without
/// Output Gain and Auto Gain).
pub fn bands_db(params: &Params, freqs: &[f64], rate: u32) -> Vec<f64> {
    let sr = rate_of(rate);
    let bands: Vec<(Band, Stage)> = (0..BANDS).filter_map(|k| band(params, k)).map(|b| (b, Stage::new(&b, sr))).collect();
    let level: f64 = bands.iter().map(|(b, _)| b.level_db()).sum();
    freqs.iter().map(|f| level + bands.iter().map(|(_, s)| lin_to_db(s.magnitude(*f, sr))).sum::<f64>()).collect()
}

/// Points of the Auto Gain grid.
const AUTO_POINTS: usize = 64;

/// The Auto Gain grid at `rate`: (frequency, K-weighting power weight), log-spaced from 20 Hz to
/// 20 kHz (or 0.45 × the rate, if lower).
pub fn auto_grid(rate: u32) -> Vec<(f64, f64)> {
    let sr = rate_of(rate);
    let rate = if rate > 0 { rate } else { 48_000 };
    let k = crate::loudness::k_weighting(rate);
    let (lo, hi) = (20f64, (sr * 0.45).clamp(40.0, 20_000.0));
    (0..AUTO_POINTS)
        .map(|i| {
            let f = lo * (hi / lo).powf(i as f64 / (AUTO_POINTS - 1) as f64);
            let w_db = k[0].magnitude_db(f, sr) + k[1].magnitude_db(f, sr);
            (f, 10f64.powf(w_db / 10.0))
        })
        .collect()
}

/// The K-weighted mean (dB) of `curve` sampled on [`auto_grid`]`(rate)`.
pub fn k_weighted_mean(grid: &[(f64, f64)], curve: &[f64]) -> f64 {
    let (mut sum, mut wsum) = (0.0, 0.0);
    for ((_, w), v) in grid.iter().zip(curve) {
        sum += w * v;
        wsum += w;
    }
    if wsum > 0.0 { sum / wsum } else { 0.0 }
}

/// Auto Gain's compensation (dB) for `params`: 0 when Auto Gain is off, else minus the K-weighted
/// mean of the bands' response over the grid.
pub fn auto_gain_db(params: &Params, rate: u32) -> f64 {
    if !params.b(AUTO_GAIN) {
        return 0.0;
    }
    let grid = auto_grid(rate);
    let freqs: Vec<f64> = grid.iter().map(|(f, _)| *f).collect();
    let mean = k_weighted_mean(&grid, &bands_db(params, &freqs, rate));
    if mean.is_finite() { -mean } else { 0.0 }
}

/// Output Gain of `params` (dB, sanitised).
fn output_db(v: f64) -> f64 {
    fin(v, 0.0).clamp(-MAX_GAIN, MAX_GAIN)
}

/// The EQ's whole response (dB) at `freqs`: the bands, Output Gain and Auto Gain. The graph and the
/// tests share it.
pub fn response_db(params: &Params, freqs: &[f64], rate: u32) -> Vec<f64> {
    let flat = output_db(params.f(OUTPUT_GAIN)) + auto_gain_db(params, rate);
    bands_db(params, freqs, rate).into_iter().map(|v| v + flat).collect()
}

/// The slot a new band goes in (0-based): the first disabled slot after the last enabled one, else
/// the first disabled slot; `None` when all eight are in use. (With the defaults that is band 5:
/// band 1, the Low Cut, stays free for its cut.)
pub fn free_slot(params: &Params) -> Option<usize> {
    let on = |k: &usize| params.b(BAND_IDS[*k][ENABLE]);
    let after = (0..BANDS).rfind(on).map_or(0, |k| k + 1);
    (after..BANDS).find(|k| !on(k)).or_else(|| (0..BANDS).find(|k| !on(k)))
}

/// Default (enable, type, frequency, gain, Q, slope index) of each slot: band 1 a Low Cut at 80 Hz
/// (off), bands 2-4 Bells at 0 dB (on), 5-7 Bells (off), 8 a High Cut at 16 kHz (off).
const DEFAULTS: [(bool, BandType, f64, f64, f64, u32); BANDS] = [
    (false, BandType::LowCut, 80.0, 0.0, std::f64::consts::FRAC_1_SQRT_2, 1),
    (true, BandType::Bell, 250.0, 0.0, 1.0, 1),
    (true, BandType::Bell, 1000.0, 0.0, 1.0, 1),
    (true, BandType::Bell, 4000.0, 0.0, 1.0, 1),
    (false, BandType::Bell, 120.0, 0.0, 1.0, 1),
    (false, BandType::Bell, 600.0, 0.0, 1.0, 1),
    (false, BandType::Bell, 2500.0, 0.0, 1.0, 1),
    (false, BandType::HighCut, 16_000.0, 0.0, std::f64::consts::FRAC_1_SQRT_2, 1),
];

/// `ec.audio.eq`.
pub struct Eq;

impl RackEffect for Eq {
    fn spec(&self) -> EffectSpec {
        let mut params: Vec<ParamSpec> = Vec::with_capacity(BANDS * 6 + 2);
        for k in 0..BANDS {
            let (on, kind, f, g, q, slope) = DEFAULTS[k];
            let (ids, labels) = (&BAND_IDS[k], &BAND_LABELS[k]);
            params.push(p(ids[ENABLE], labels[ENABLE], Value::Bool(on), ParamUi::Checkbox));
            params.push(p(ids[TYPE], labels[TYPE], Value::Enum(kind.index()), popup(&TYPES)));
            params.push(p(ids[FREQUENCY], labels[FREQUENCY], num(f), slider(MIN_FREQ, MAX_FREQ, 20.0, 20_000.0, 0)));
            params.push(p(ids[GAIN], labels[GAIN], num(g), slider(-MAX_GAIN, MAX_GAIN, -24.0, 24.0, 1)));
            params.push(p(ids[Q], labels[Q], num(q), slider(MIN_Q, MAX_Q, 0.1, 30.0, 2)));
            params.push(p(ids[SLOPE], labels[SLOPE], Value::Enum(slope), popup(&SLOPES)));
        }
        params.push(p(OUTPUT_GAIN, "Output Gain (dB)", num(0.0), slider(-MAX_GAIN, MAX_GAIN, -24.0, 24.0, 1)));
        params.push(p(AUTO_GAIN, "Auto Gain", Value::Bool(false), ParamUi::Checkbox));
        EffectSpec { id: ID, name: "EQ", category: "Audio", params, render: passthrough, gpu: false, float: true }
    }

    /// The slowest enabled band's settle time, capped at 10 s.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        (0..BANDS).filter_map(|k| band(p, k)).map(|b| b.settle()).fold(0.0, f64::max).min(MAX_PREROLL)
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 || steps.is_empty() {
            return;
        }
        let sr = f64::from(rate);
        // Auto Gain per step (a static function of the step's parameters), ramped in dB between steps.
        let autos: Vec<f64> = steps.iter().map(|s| auto_gain_db(&s.params, rate)).collect();
        let auto_of = |p: &Params| steps.iter().position(|s| std::ptr::eq(&s.params, p)).and_then(|i| autos.get(i).copied()).unwrap_or(0.0);
        let mut running: Vec<Option<Running>> = (0..BANDS).map(|_| None).collect();
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let mut level = 0.0;
            for (k, slot) in running.iter_mut().enumerate() {
                let Some(b) = band_in(&pc, k) else {
                    *slot = None;
                    continue;
                };
                match slot {
                    Some(r) if r.kind == b.kind && r.order == b.order => r.ch.iter_mut().for_each(|s| s.set(&b, sr)),
                    _ => *slot = Some(Running { kind: b.kind, order: b.order, ch: [Stage::new(&b, sr), Stage::new(&b, sr)] }),
                }
                level += b.level_db();
            }
            let auto = Ramp::linear(auto_of(pc.a), auto_of(pc.b)).at(pc.x);
            let gain_db = output_db(pc.lin(OUTPUT_GAIN)) + auto + level;
            let any = running.iter().any(Option::is_some);
            // Nothing enabled and unity gain: the piece stays exactly as it is.
            if !any && gain_db == 0.0 {
                return;
            }
            let gain = db_to_lin(gain_db);
            let end = (pc.end * 2).min(buf.len());
            let start = (pc.start * 2).min(end);
            for fr in buf[start..end].as_chunks_mut::<2>().0 {
                for (c, v) in fr.iter_mut().enumerate() {
                    let mut y = sane(*v);
                    for r in running.iter_mut().flatten() {
                        y = r.ch[c].tick(y);
                    }
                    *v = flush(y * gain) as f32;
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------------------------

/// One band of a preset: type, frequency (Hz), gain (dB), Q, slope (dB/oct, cuts only).
#[derive(Clone, Copy, Debug)]
pub struct PresetBand {
    pub kind: BandType,
    pub freq: f64,
    pub gain: f64,
    pub q: f64,
    pub slope: u32,
}

const fn pb(kind: BandType, freq: f64, gain: f64, q: f64, slope: u32) -> PresetBand {
    PresetBand { kind, freq, gain, q, slope }
}

/// A built-in EQ preset: the bands it enables (in slots 1, 2, …; the other slots are disabled),
/// Output Gain 0 dB, Auto Gain off.
#[derive(Clone, Copy, Debug)]
pub struct Preset {
    pub id: &'static str,
    pub name: &'static str,
    pub bands: &'static [PresetBand],
}

const BW: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// The built-in presets (the EQ header's ▾ menu, `audio.eqPreset`; Effects & Presets lists them
/// as the looks `ec.audio.eq/<slug>` now).
pub const PRESETS: &[Preset] = &[
    // A 24 dB/oct Low Cut at 100 Hz (−3 dB there) and a gentle −2 dB dip at 200 Hz against the
    // proximity boom.
    Preset {
        id: "voiceLowRolloff",
        name: "Voice: Low Rolloff for Speech",
        bands: &[pb(BandType::LowCut, 100.0, 0.0, BW, 24), pb(BandType::Bell, 200.0, -2.0, 1.4, 12)],
    },
    Preset { id: "voicePresence", name: "Voice: Presence", bands: &[pb(BandType::Bell, 4000.0, 3.0, 1.0, 12)] },
    Preset { id: "voiceDeMud", name: "Voice: De-Mud", bands: &[pb(BandType::Bell, 300.0, -3.0, 1.2, 12)] },
    Preset {
        id: "voiceTelephone",
        name: "Voice: Telephone / Radio",
        bands: &[pb(BandType::LowCut, 300.0, 0.0, BW, 24), pb(BandType::HighCut, 3400.0, 0.0, BW, 24)],
    },
    Preset {
        id: "humNotch50",
        name: "Hum Notch 50 Hz",
        bands: &[pb(BandType::Notch, 50.0, 0.0, 30.0, 12), pb(BandType::Notch, 100.0, 0.0, 30.0, 12), pb(BandType::Notch, 150.0, 0.0, 30.0, 12)],
    },
    Preset {
        id: "humNotch60",
        name: "Hum Notch 60 Hz",
        bands: &[pb(BandType::Notch, 60.0, 0.0, 30.0, 12), pb(BandType::Notch, 120.0, 0.0, 30.0, 12), pb(BandType::Notch, 180.0, 0.0, 30.0, 12)],
    },
    Preset { id: "bassBoost", name: "Bass Boost", bands: &[pb(BandType::LowShelf, 100.0, 6.0, BW, 12)] },
    Preset { id: "trebleBoost", name: "Treble Boost", bands: &[pb(BandType::HighShelf, 8000.0, 6.0, BW, 12)] },
    Preset { id: "rumbleCut", name: "Rumble Cut (40 Hz)", bands: &[pb(BandType::LowCut, 40.0, 0.0, BW, 24)] },
];

/// The preset with `id`.
pub fn preset(id: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.id == id)
}

/// The parameter values preset `pr` sets: every slot's Enable (its bands in slots 1, 2, …), each
/// used slot's type, frequency, gain, Q and slope, Output Gain 0 and Auto Gain off.
pub fn preset_values(pr: &Preset) -> Vec<(&'static str, Value)> {
    let mut out = Vec::with_capacity(BANDS * 6 + 2);
    for (k, ids) in BAND_IDS.iter().enumerate() {
        match pr.bands.get(k) {
            Some(b) => {
                out.push((ids[ENABLE], Value::Bool(true)));
                out.push((ids[TYPE], Value::Enum(b.kind.index())));
                out.push((ids[FREQUENCY], Value::Scalar(b.freq)));
                out.push((ids[GAIN], Value::Scalar(b.gain)));
                out.push((ids[Q], Value::Scalar(b.q)));
                out.push((ids[SLOPE], Value::Enum(slope_index(b.slope))));
            }
            None => out.push((ids[ENABLE], Value::Bool(false))),
        }
    }
    out.push((OUTPUT_GAIN, Value::Scalar(0.0)));
    out.push((AUTO_GAIN, Value::Bool(false)));
    out
}

/// The EQ's defaults with `pr` applied (what a fresh EQ with the preset holds).
pub fn preset_params(pr: &Preset) -> Params {
    let mut params = Params::default();
    for ps in &Eq.spec().params {
        params.values.insert(ps.id.to_string(), ps.default.clone());
    }
    for (id, v) in preset_values(pr) {
        params.values.insert(id.to_string(), v);
    }
    params
}

#[cfg(test)]
#[path = "audio_eq_tests.rs"]
mod tests;

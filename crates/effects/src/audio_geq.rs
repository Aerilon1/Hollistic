//! Effect ▸ Audio ▸ **Graphic EQ** (`ec.audio.graphiceq`), a rack effect
//! ([`crate::audio_rack`]): 10 octave or 31 third-octave sliders (±12 dB) at the ISO centre
//! frequencies, plus Output Gain.
//!
//! - **Bands.** The `bands` popup (append-only) picks the 10 octave centres (31.5 Hz … 16 kHz) or all
//!   31 third-octave ones (20 Hz … 20 kHz). The sliders are always the 31 flat parameters `g01 …
//!   g31` (the mixdown reads only flat ids);
//!   with 10 bands the other 21 are hidden in Effect Controls ([`shown`]) and ignored, and keep their
//!   values for when the popup goes back to 31.
//! - **Filters.** One constant-Q bell on the SVF per band (Q 1.414 for an octave, 4.318 for a
//!   third: the Q whose bandwidth is that many octaves; widened towards the
//!   Nyquist frequency so the bandwidth holds after the bilinear transform, [`bell_q`]). Bands above
//!   0.45 × the rate are skipped.
//! - **Interaction compensation.** Cascaded bells overlap: with every slider at +6 dB the plain
//!   cascade gives about +9 dB. [`Compensator`] measures how much each bell moves every centre
//!   (at a nominal 6 dB, once per mode and rate) and solves the cascade's bell gains so each
//!   slider's value is what the curve shows at its centre. A slider alone at ±6 dB therefore reads
//!   ±6 dB (± 0.5) at its own centre, and a flat setting is exactly flat. [`response_db`] is the
//!   exact magnitude of the filters the mixdown runs, so the graph shows what is heard.
//! - All sliders at 0 dB and Output Gain 0 leaves the audio bit for bit as it was.

use crate::audio_dsp::{MAX_PREROLL, Svf, SvfMode, settle_seconds};
use crate::audio_eq::MAX_GAIN;
use crate::audio_rack::{RackEffect, Step, passthrough, pieces};
use crate::loudness::flush;
use crate::{EffectSpec, ParamSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.audio.graphiceq";

/// The `bands` popup id and its entries (append-only: the index is stored).
pub const BANDS_ID: &str = "bands";
pub const MODES: [&str; 2] = ["10 bands (octave)", "31 bands (1/3 octave)"];

pub const OUTPUT_GAIN: &str = "outputGain";

/// Number of slider parameters.
pub const SLIDERS: usize = 31;

/// A slider's range (dB).
pub const MAX_DB: f64 = 12.0;

/// The ISO 266 third-octave centres (Hz), 20 Hz … 20 kHz.
pub const CENTRES: [f64; SLIDERS] = [
    20.0, 25.0, 31.5, 40.0, 50.0, 63.0, 80.0, 100.0, 125.0, 160.0, 200.0, 250.0, 315.0, 400.0, 500.0, 630.0, 800.0, 1000.0, 1250.0, 1600.0, 2000.0, 2500.0,
    3150.0, 4000.0, 5000.0, 6300.0, 8000.0, 10_000.0, 12_500.0, 16_000.0, 20_000.0,
];

/// The slider parameters' ids, in [`CENTRES`] order.
pub const IDS: [&str; SLIDERS] = [
    "g01", "g02", "g03", "g04", "g05", "g06", "g07", "g08", "g09", "g10", "g11", "g12", "g13", "g14", "g15", "g16", "g17", "g18", "g19", "g20", "g21", "g22",
    "g23", "g24", "g25", "g26", "g27", "g28", "g29", "g30", "g31",
];

const LABELS: [&str; SLIDERS] = [
    "20 Hz (dB)",
    "25 Hz (dB)",
    "31.5 Hz (dB)",
    "40 Hz (dB)",
    "50 Hz (dB)",
    "63 Hz (dB)",
    "80 Hz (dB)",
    "100 Hz (dB)",
    "125 Hz (dB)",
    "160 Hz (dB)",
    "200 Hz (dB)",
    "250 Hz (dB)",
    "315 Hz (dB)",
    "400 Hz (dB)",
    "500 Hz (dB)",
    "630 Hz (dB)",
    "800 Hz (dB)",
    "1 kHz (dB)",
    "1.25 kHz (dB)",
    "1.6 kHz (dB)",
    "2 kHz (dB)",
    "2.5 kHz (dB)",
    "3.15 kHz (dB)",
    "4 kHz (dB)",
    "5 kHz (dB)",
    "6.3 kHz (dB)",
    "8 kHz (dB)",
    "10 kHz (dB)",
    "12.5 kHz (dB)",
    "16 kHz (dB)",
    "20 kHz (dB)",
];

/// Indices (into [`CENTRES`]) of the ten octave centres: 31.5 Hz, 63, 125, 250, 500, 1 k, 2 k, 4 k,
/// 8 k, 16 k.
pub const OCTAVE: [usize; 10] = [2, 5, 8, 11, 14, 17, 20, 23, 26, 29];

/// Every index.
const ALL: [usize; SLIDERS] = {
    let mut a = [0; SLIDERS];
    let mut i = 0;
    while i < SLIDERS {
        a[i] = i;
        i += 1;
    }
    a
};

/// The Q whose bandwidth is one octave, and the one for a third of an octave: `2^(N/2) / (2^N − 1)`.
const Q_OCTAVE: f64 = std::f64::consts::SQRT_2;
const Q_THIRD: f64 = 4.318_473_046_963_146;

/// The gain (dB) the interaction matrix is measured at.
const NOMINAL_DB: f64 = 6.0;

/// The largest bell gain compensation may ask for (dB).
const MAX_COMP_DB: f64 = 36.0;

/// Highest centre used, as a fraction of the sample rate.
const MAX_CENTRE_RATIO: f64 = 0.45;

/// The band layout the `bands` popup picks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Octave,
    Third,
}

impl Mode {
    /// The mode of popup index `i` (an unknown index reads as the first).
    pub fn from_index(i: u32) -> Mode {
        if i == 1 { Mode::Third } else { Mode::Octave }
    }
    /// Its popup index.
    pub fn index(self) -> u32 {
        match self {
            Mode::Octave => 0,
            Mode::Third => 1,
        }
    }
    /// The slots (indices into [`CENTRES`]) it uses.
    pub fn slots(self) -> &'static [usize] {
        match self {
            Mode::Octave => &OCTAVE,
            Mode::Third => &ALL,
        }
    }
    /// The bells' constant Q.
    pub fn q(self) -> f64 {
        match self {
            Mode::Octave => Q_OCTAVE,
            Mode::Third => Q_THIRD,
        }
    }
}

/// The mode `p` holds.
pub fn mode(p: &Params) -> Mode {
    Mode::from_index(p.e(BANDS_ID))
}

/// Does Effect Controls show parameter `param`? With 10 bands only the octave sliders are shown.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> bool {
    match IDS.iter().position(|id| *id == param) {
        Some(i) => Mode::from_index(e(BANDS_ID)).slots().contains(&i),
        None => true,
    }
}

/// The slider values of `p` (dB, clamped to ±[`MAX_DB`]; non-finite reads 0) by [`CENTRES`] index.
pub fn sliders(p: &Params) -> [f64; SLIDERS] {
    let mut out = [0.0; SLIDERS];
    for (o, id) in out.iter_mut().zip(IDS) {
        *o = clean(p.f(id));
    }
    out
}

fn clean(v: f64) -> f64 {
    if v.is_finite() { v.clamp(-MAX_DB, MAX_DB) } else { 0.0 }
}

fn output_db(v: f64) -> f64 {
    if v.is_finite() { v.clamp(-MAX_GAIN, MAX_GAIN) } else { 0.0 }
}

#[inline]
fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

#[inline]
fn lin_to_db(m: f64) -> f64 {
    20.0 * m.max(1e-6).log10()
}

/// A sample as `f64`, NaN and infinity read as silence.
#[inline]
fn sane(v: f32) -> f64 {
    if v.is_finite() { f64::from(v) } else { 0.0 }
}

fn rate_of(rate: u32) -> f64 {
    if rate > 0 { f64::from(rate) } else { 48_000.0 }
}

/// Solves the cascade's bell gains from the sliders (see the module docs).
#[derive(Clone, Debug)]
pub struct Compensator {
    mode: Mode,
    /// Active slots (indices into [`CENTRES`]): the mode's, below 0.45 × the rate.
    slots: Vec<usize>,
    /// The inverse interaction matrix, row-major over `slots`.
    inverse: Vec<f64>,
    sr: f64,
}

impl Compensator {
    /// The compensator for `mode` at `rate` Hz.
    pub fn new(mode: Mode, rate: u32) -> Compensator {
        let sr = rate_of(rate);
        let slots: Vec<usize> = mode.slots().iter().copied().filter(|i| CENTRES[*i] <= sr * MAX_CENTRE_RATIO).collect();
        let n = slots.len();
        // m[i][j]: how many dB (per dB of bell gain) bell j adds at centre i.
        let mut m = vec![0.0; n * n];
        for (j, sj) in slots.iter().enumerate() {
            let bell = Svf::new(SvfMode::Bell(NOMINAL_DB), sr, CENTRES[*sj], bell_q(mode, CENTRES[*sj], sr));
            for (i, si) in slots.iter().enumerate() {
                m[i * n + j] = lin_to_db(bell.magnitude(CENTRES[*si], sr)) / NOMINAL_DB;
            }
        }
        let inverse = invert(&m, n).unwrap_or_else(|| identity(n));
        Compensator { mode, slots, inverse, sr }
    }

    /// The mode it was built for.
    pub fn mode(&self) -> Mode {
        self.mode
    }

    /// The active slots (indices into [`CENTRES`]).
    pub fn slots(&self) -> &[usize] {
        &self.slots
    }

    /// The SVF Q of slot `slot`'s bell ([`bell_q`]).
    pub fn q(&self, slot: usize) -> f64 {
        bell_q(self.mode, CENTRES[slot], self.sr)
    }

    /// The bell gain (dB) of each slot (by [`CENTRES`] index; 0 for slots that are not active) that
    /// makes the cascade read `targets` (dB, by [`CENTRES`] index) at the centres.
    pub fn gains(&self, targets: &[f64; SLIDERS]) -> [f64; SLIDERS] {
        let n = self.slots.len();
        let mut out = [0.0; SLIDERS];
        for (i, si) in self.slots.iter().enumerate() {
            let row = &self.inverse[i * n..(i + 1) * n];
            let g: f64 = row.iter().zip(&self.slots).map(|(r, sj)| r * targets[*sj]).sum();
            out[*si] = if g.is_finite() { g.clamp(-MAX_COMP_DB, MAX_COMP_DB) } else { 0.0 };
        }
        out
    }

    /// The cascade's response (dB, without Output Gain) at `freqs` for bell `gains` (as from
    /// [`Compensator::gains`]).
    pub fn response_db(&self, gains: &[f64; SLIDERS], freqs: &[f64]) -> Vec<f64> {
        let bells: Vec<Svf> = self.slots.iter().map(|s| Svf::new(SvfMode::Bell(gains[*s]), self.sr, CENTRES[*s], self.q(*s))).collect();
        freqs.iter().map(|f| bells.iter().map(|b| lin_to_db(b.magnitude(*f, self.sr))).sum()).collect()
    }
}

/// The SVF Q whose bell at `f0` is `mode`'s bandwidth (one octave or a third)
/// wide *after* the bilinear transform: the transform squeezes a bell towards the Nyquist frequency,
/// so a constant analogue Q gave the high bands narrower bells, and with every slider at +6 dB the
/// curve sagged 3 dB (10 bands) to 5 dB (31 bands) between the top centres. RBJ's Audio EQ Cookbook:
/// `1/Q = 2 sinh(ln 2 / 2 · BW · w0 / sin w0)`, `BW` in octaves; low bands keep `mode.q()`.
pub fn bell_q(mode: Mode, f0: f64, sr: f64) -> f64 {
    let q = mode.q();
    let w0 = std::f64::consts::TAU * f0 / sr;
    let s = w0.sin();
    if !w0.is_finite() || w0 <= 0.0 || s <= 1e-9 {
        return q;
    }
    let ln2 = std::f64::consts::LN_2;
    let bw = 2.0 / ln2 * (1.0 / (2.0 * q)).asinh();
    let x = (ln2 / 2.0 * bw * w0 / s).sinh();
    if x.is_finite() && x > 0.0 { 1.0 / (2.0 * x) } else { q }
}

fn identity(n: usize) -> Vec<f64> {
    let mut m = vec![0.0; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

/// The inverse of the `n × n` row-major matrix `a` (Gauss-Jordan with partial pivoting), `None` when
/// it is singular.
fn invert(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut m = a.to_vec();
    let mut inv = identity(n);
    for col in 0..n {
        let pivot = (col..n).max_by(|x, y| m[x * n + col].abs().total_cmp(&m[y * n + col].abs()))?;
        let d = m[pivot * n + col];
        if !d.is_finite() || d.abs() < 1e-12 {
            return None;
        }
        if pivot != col {
            for k in 0..n {
                m.swap(pivot * n + k, col * n + k);
                inv.swap(pivot * n + k, col * n + k);
            }
        }
        for k in 0..n {
            m[col * n + k] /= d;
            inv[col * n + k] /= d;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let f = m[row * n + col];
            if f == 0.0 {
                continue;
            }
            for k in 0..n {
                m[row * n + k] -= f * m[col * n + k];
                inv[row * n + k] -= f * inv[col * n + k];
            }
        }
    }
    Some(inv)
}

/// The whole response (dB) at `freqs`: the sliders' compensated cascade and Output Gain. The graph
/// and the tests share it.
pub fn response_db(params: &Params, freqs: &[f64], rate: u32) -> Vec<f64> {
    let comp = Compensator::new(mode(params), rate);
    let gains = comp.gains(&sliders(params));
    let out = output_db(params.f(OUTPUT_GAIN));
    comp.response_db(&gains, freqs).into_iter().map(|v| v + out).collect()
}

/// `ec.audio.graphiceq`.
pub struct GraphicEq;

impl RackEffect for GraphicEq {
    fn spec(&self) -> EffectSpec {
        let mut params: Vec<ParamSpec> = Vec::with_capacity(SLIDERS + 2);
        params.push(p(BANDS_ID, "Bands", effectcraft_keyframe::Value::Enum(0), popup(&MODES)));
        for (id, label) in IDS.iter().zip(LABELS) {
            params.push(p(id, label, num(0.0), slider(-MAX_DB, MAX_DB, -MAX_DB, MAX_DB, 1)));
        }
        params.push(p(OUTPUT_GAIN, "Output Gain (dB)", num(0.0), slider(-MAX_GAIN, MAX_GAIN, -24.0, 24.0, 1)));
        EffectSpec { id: ID, name: "Graphic EQ", category: "Audio", params, render: passthrough, gpu: false, float: true }
    }

    /// The slowest bell's settle time (the formula at its Q times its boost), capped at 10 s.
    fn preroll(&self, p: &Params, rate: u32) -> f64 {
        let comp = Compensator::new(mode(p), rate);
        let gains = comp.gains(&sliders(p));
        comp.slots()
            .iter()
            .filter(|s| gains[**s].abs() > 1e-6)
            .map(|s| settle_seconds(CENTRES[*s], comp.q(*s) * 10f64.powf(gains[*s].max(0.0) / 40.0)))
            .fold(0.0, f64::max)
            .min(MAX_PREROLL)
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 || steps.is_empty() {
            return;
        }
        let sr = f64::from(rate);
        let comps = [Compensator::new(Mode::Octave, rate), Compensator::new(Mode::Third, rate)];
        let mut state = [[Svf::default(); 2]; SLIDERS];
        let mut last_mode = None;
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let m = Mode::from_index(pc.held().e(BANDS_ID));
            // A switch of the band layout clears the bells: the slots the
            // other layout doesn't use kept their state frozen and resumed it on the way back.
            if last_mode.is_some_and(|l| l != m) {
                state = [[Svf::default(); 2]; SLIDERS];
            }
            last_mode = Some(m);
            let comp = &comps[m.index() as usize];
            let mut targets = [0.0; SLIDERS];
            for s in comp.slots() {
                targets[*s] = clean(pc.lin(IDS[*s]));
            }
            let out_db = output_db(pc.lin(OUTPUT_GAIN));
            let flat = comp.slots().iter().all(|s| targets[*s] == 0.0);
            // A flat piece clears the bells whatever the Output Gain: they
            // used to freeze their state over a flat stretch with Output Gain ≠ 0 and resume it
            // when a slider moved again, so the output there depended on audio from before the
            // stretch (and on where the block, with no pre-roll for a flat start, began).
            if flat {
                state = [[Svf::default(); 2]; SLIDERS];
            }
            // Every slider at 0 dB and unity output: the piece stays exactly as it is.
            if flat && out_db == 0.0 {
                return;
            }
            let gains = comp.gains(&targets);
            for s in comp.slots() {
                for ch in &mut state[*s] {
                    ch.set(SvfMode::Bell(gains[*s]), sr, CENTRES[*s], comp.q(*s));
                }
            }
            let gain = db_to_lin(out_db);
            let end = (pc.end * 2).min(buf.len());
            let start = (pc.start * 2).min(end);
            for fr in buf[start..end].as_chunks_mut::<2>().0 {
                for (c, v) in fr.iter_mut().enumerate() {
                    let mut y = sane(*v);
                    if !flat {
                        for s in comp.slots() {
                            y = state[*s][c].tick(y);
                        }
                    }
                    *v = flush(y * gain) as f32;
                }
            }
        });
    }
}

#[cfg(test)]
#[path = "audio_geq_tests.rs"]
mod tests;

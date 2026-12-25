//! Audio utility effects (Effect ▸ Audio): **Multi-Tap Delay**, **Phaser** and
//! **Wah-Wah**, as rack effects ([`crate::audio_rack`]): their parameters move smoothly under
//! automation and any block split gives the same sound (the mixdown runs them from a cleared
//! state through their pre-roll).
//!
//! All parameter ids are flat (no `group/param`): the mixdown reads only an effect group's direct
//! properties.
//!
//! The Phaser and the Wah-Wah sweep with an LFO of the **absolute layer time** (`start + i / rate`,
//! the same as upstream's Flange & Chorus), so a block that starts later sees the same phase.
//! Their sweep position and filter coefficients are computed per sample, not per automation piece,
//! so the result doesn't depend on where a block's pieces fall. The LFO rate is read from the
//! buffer's first step (phase = rate × time makes a moving rate jump the phase): the rate follows
//! keys at block granularity, every other parameter is interpolated.

use std::f64::consts::{FRAC_1_SQRT_2, PI, TAU};

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::audio_dsp::{MAX_PREROLL, Svf, SvfMode, settle_seconds};
use crate::audio_rack::{Piece, RackEffect, Step, passthrough, pieces};
use crate::loudness::flush;
use crate::{EffectSpec, ParamSpec, Params, num, p, popup, slider};

pub const MULTITAP_ID: &str = "ec.audio.multitap";
pub const PHASER_ID: &str = "ec.audio.phaser";
pub const WAH_ID: &str = "ec.audio.wah";

fn spec(id: &'static str, name: &'static str, params: Vec<ParamSpec>) -> EffectSpec {
    EffectSpec { id, name, category: "Audio", params, render: passthrough, gpu: false, float: true }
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

/// The interleaved stereo frames of piece `pc` in `buf`.
fn frames_of<'b>(buf: &'b mut [f32], pc: &Piece) -> &'b mut [[f32; 2]] {
    let end = (pc.end * 2).min(buf.len());
    let start = (pc.start * 2).min(end);
    buf[start..end].as_chunks_mut::<2>().0
}

/// One-pole smoothing coefficient for a time constant of `ms` milliseconds (0 ms: instant).
fn smoothing(ms: f64, sr: f64) -> f64 {
    if ms > 0.0 && sr > 0.0 { (-1.0 / (ms / 1000.0 * sr)).exp() } else { 0.0 }
}

// ---------------------------------------------------------------------------------------------
// Multi-Tap Delay
// ---------------------------------------------------------------------------------------------

const TAPS: usize = 4;

/// The longest tap time (ms): the delay line holds this much.
pub const MULTITAP_MAX_MS: f64 = 4000.0;

/// Parameter ids of tap `k`: enable, time (ms), level (dB), pan.
const TAP_IDS: [[&str; 4]; TAPS] = [
    ["tap1Enable", "tap1Time", "tap1Level", "tap1Pan"],
    ["tap2Enable", "tap2Time", "tap2Level", "tap2Pan"],
    ["tap3Enable", "tap3Time", "tap3Level", "tap3Pan"],
    ["tap4Enable", "tap4Time", "tap4Level", "tap4Pan"],
];
const TAP_LABELS: [[&str; 4]; TAPS] = [
    ["Tap 1", "Tap 1 Time (ms)", "Tap 1 Level (dB)", "Tap 1 Pan"],
    ["Tap 2", "Tap 2 Time (ms)", "Tap 2 Level (dB)", "Tap 2 Pan"],
    ["Tap 3", "Tap 3 Time (ms)", "Tap 3 Level (dB)", "Tap 3 Pan"],
    ["Tap 4", "Tap 4 Time (ms)", "Tap 4 Level (dB)", "Tap 4 Pan"],
];
const TAP_ON: [bool; TAPS] = [true, true, false, false];
const TAP_TIME: [f64; TAPS] = [250.0, 500.0, 750.0, 1000.0];
const TAP_LEVEL: [f64; TAPS] = [-6.0, -9.0, -12.0, -15.0];
const TAP_PAN: [f64; TAPS] = [-40.0, 40.0, -20.0, 20.0];

/// The feedback repeats stop mattering below this (−90 dB): the pre-roll runs until then, so a
/// block that starts later has the same repeats to within 3e-5 of the signal.
const REPEAT_FLOOR: f64 = 3.2e-5;

/// Time of tap `k` in ms (clamped), from any parameter set.
fn tap_ms(p: &Params, k: usize) -> f64 {
    fin(p.f(TAP_IDS[k][1]), TAP_TIME[k]).clamp(1.0, MULTITAP_MAX_MS)
}

fn feedback_of(v: f64) -> f64 {
    (fin(v, 0.0) / 100.0).clamp(0.0, 0.95)
}

/// A stereo delay line read with linear interpolation: `read(d)` is the input `d` frames ago
/// (`d` ≥ 1, fractional).
struct Line {
    buf: Vec<[f64; 2]>,
    pos: usize,
}

impl Line {
    fn new(sr: f64) -> Line {
        Line { buf: vec![[0.0; 2]; (MULTITAP_MAX_MS / 1000.0 * sr).ceil() as usize + 4], pos: 0 }
    }
    fn read(&self, d: f64) -> [f64; 2] {
        let n = self.buf.len();
        let i = (d.floor().max(1.0) as usize).min(n - 2);
        let frac = (d - i as f64).clamp(0.0, 1.0);
        let a = self.buf[(self.pos + n - i) % n];
        let b = self.buf[(self.pos + n - i - 1) % n];
        [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac]
    }
    fn push(&mut self, v: [f64; 2]) {
        self.buf[self.pos] = v;
        self.pos = (self.pos + 1) % self.buf.len();
    }
}

/// `ec.audio.multitap`: four taps of one stereo delay line, each with its own time, level and
/// balance; the feedback comes from the longest enabled tap (through an optional low-pass), so
/// every repeat is a whole round trip of that tap.
pub struct MultiTap;

impl RackEffect for MultiTap {
    fn spec(&self) -> EffectSpec {
        let mut params = Vec::new();
        for k in 0..TAPS {
            params.push(p(TAP_IDS[k][0], TAP_LABELS[k][0], Value::Bool(TAP_ON[k]), ParamUi::Checkbox));
            params.push(p(TAP_IDS[k][1], TAP_LABELS[k][1], num(TAP_TIME[k]), slider(1.0, MULTITAP_MAX_MS, 1.0, 2000.0, 1)));
            params.push(p(TAP_IDS[k][2], TAP_LABELS[k][2], num(TAP_LEVEL[k]), slider(-60.0, 12.0, -60.0, 12.0, 1)));
            params.push(p(TAP_IDS[k][3], TAP_LABELS[k][3], num(TAP_PAN[k]), slider(-100.0, 100.0, -100.0, 100.0, 0)));
        }
        params.push(p("feedback", "Feedback (%)", num(0.0), slider(0.0, 95.0, 0.0, 95.0, 1)));
        params.push(p("feedbackHighCut", "Feedback High Cut (Hz)", num(0.0), slider(0.0, 20000.0, 0.0, 20000.0, 0)));
        params.push(p("dryOut", "Dry Out (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)));
        params.push(p("wetOut", "Wet Out (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)));
        spec(MULTITAP_ID, "Multi-Tap Delay", params)
    }

    /// The longest enabled tap times the round trips until the repeats fall below −90 dB (upstream
    /// Delay's rule at a lower floor, so blocks agree to 1e-4), capped at 10 s.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let longest = (0..TAPS).filter(|k| p.b(TAP_IDS[*k][0])).map(|k| tap_ms(p, k)).fold(0.0, f64::max) / 1000.0;
        if longest <= 0.0 {
            return 0.0;
        }
        let fb = feedback_of(p.f("feedback"));
        let trips = if fb > 1e-3 { (REPEAT_FLOOR.ln() / fb.ln()).ceil() + 1.0 } else { 1.0 };
        let cut = fin(p.f("feedbackHighCut"), 0.0);
        let settle = if cut > 0.0 { settle_seconds(cut, FRAC_1_SQRT_2) } else { 0.0 };
        (longest * trips + settle).min(MAX_PREROLL)
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, _start: f64) {
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let mut line = Line::new(sr);
        let mut lp = [Svf::default(); 2];
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let held = pc.held();
            // (delay in frames, left gain, right gain) of every enabled tap.
            let mut taps: Vec<(f64, f64, f64)> = Vec::with_capacity(TAPS);
            for k in 0..TAPS {
                if !held.b(TAP_IDS[k][0]) {
                    continue;
                }
                let t = fin(pc.lin(TAP_IDS[k][1]), TAP_TIME[k]).clamp(1.0, MULTITAP_MAX_MS);
                let g = db_to_lin(fin(pc.lin(TAP_IDS[k][2]), TAP_LEVEL[k]).clamp(-60.0, 12.0));
                // Balance: the side the pan points away from is turned down, the other stays at 1.
                let pan = fin(pc.lin(TAP_IDS[k][3]), 0.0).clamp(-100.0, 100.0) / 100.0;
                taps.push(((t / 1000.0 * sr).max(1.0), g * (1.0 - pan.max(0.0)), g * (1.0 + pan.min(0.0))));
            }
            let longest = taps.iter().map(|t| t.0).fold(0.0, f64::max);
            let fb = if taps.is_empty() { 0.0 } else { feedback_of(pc.lin("feedback")) };
            let cut = fin(pc.log("feedbackHighCut"), 0.0).min(sr * 0.45);
            if cut > 0.0 {
                for f in lp.iter_mut() {
                    f.set(SvfMode::LowPass, sr, cut, FRAC_1_SQRT_2);
                }
            }
            let dry = (fin(pc.lin("dryOut"), 100.0) / 100.0).max(0.0);
            let wet = (fin(pc.lin("wetOut"), 100.0) / 100.0).max(0.0);
            for fr in frames_of(buf, &pc) {
                let x = [sane(fr[0]), sane(fr[1])];
                let mut w = [0.0f64; 2];
                for (d, gl, gr) in &taps {
                    let r = line.read(*d);
                    w[0] += r[0] * gl;
                    w[1] += r[1] * gr;
                }
                let mut inp = x;
                if fb > 0.0 {
                    let mut f = line.read(longest);
                    if cut > 0.0 {
                        f = [lp[0].tick(f[0]), lp[1].tick(f[1])];
                    }
                    inp = [x[0] + fb * f[0], x[1] + fb * f[1]];
                }
                line.push([flush(inp[0]), flush(inp[1])]);
                *fr = [(x[0] * dry + w[0] * wet) as f32, (x[1] * dry + w[1] * wet) as f32];
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Phaser
// ---------------------------------------------------------------------------------------------

/// The `stages` popup (append-only: the index is stored).
pub const PHASER_STAGES: [&str; 5] = ["2 Stages", "4 Stages", "6 Stages", "8 Stages", "12 Stages"];
/// The all-pass stage count of each `stages` entry.
const STAGE_COUNTS: [usize; 5] = [2, 4, 6, 8, 12];
const MAX_STAGES: usize = 12;

/// `ec.audio.phaser`: a chain of first-order all-pass stages (every stage at the same break
/// frequency) mixed with the dry signal, so notches sit where the chain's phase reaches 180°.
/// The break frequency sweeps `centre × 2^(±range / 2)` (scaled by `depth`) with an LFO of the
/// absolute layer time; the right channel's LFO leads by `stereoPhase`.
pub struct Phaser;

impl RackEffect for Phaser {
    fn spec(&self) -> EffectSpec {
        spec(
            PHASER_ID,
            "Phaser",
            vec![
                p("stages", "Stages", Value::Enum(1), popup(&PHASER_STAGES)),
                p("rate", "Rate (Hz)", num(0.5), slider(0.0, 10.0, 0.01, 5.0, 2)),
                p("depth", "Depth (%)", num(70.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
                p("centre", "Centre (Hz)", num(800.0), slider(50.0, 10000.0, 100.0, 5000.0, 0)),
                p("range", "Range (octaves)", num(2.0), slider(0.0, 6.0, 0.0, 6.0, 2)),
                p("feedback", "Feedback (%)", num(30.0), slider(-95.0, 95.0, -95.0, 95.0, 1)),
                p("stereoPhase", "Stereo Phase (degrees)", num(90.0), slider(0.0, 360.0, 0.0, 360.0, 0)),
                p("mix", "Mix (%)", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            ],
        )
    }

    /// 0.1 s for the all-pass tails plus the feedback loop's round trips (its delay is the chain's
    /// group delay at the lowest break frequency) until they fall below −80 dB.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let n = STAGE_COUNTS[(p.e("stages") as usize).min(STAGE_COUNTS.len() - 1)] as f64;
        let depth = (fin(p.f("depth"), 70.0) / 100.0).clamp(0.0, 1.0);
        let fmin = (fin(p.f("centre"), 800.0).max(20.0) * (-fin(p.f("range"), 2.0).clamp(0.0, 8.0) * 0.5 * depth).exp2()).max(5.0);
        let fb = (fin(p.f("feedback"), 0.0) / 100.0).abs().clamp(0.0, 0.95);
        let trips = if fb > 0.01 { (1e-4f64.ln() / fb.ln()).ceil() } else { 0.0 };
        (0.1 + trips * n / (PI * fmin)).min(MAX_PREROLL)
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, start: f64) {
        let Some(first) = steps.first() else { return };
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let lfo_rate = fin(first.params.f("rate"), 0.5).clamp(0.0, 20.0);
        let mut state = [[0.0f64; MAX_STAGES]; 2];
        let mut last = [0.0f64; 2];
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let n = STAGE_COUNTS[(pc.held().e("stages") as usize).min(STAGE_COUNTS.len() - 1)];
            let depth = (fin(pc.lin("depth"), 70.0) / 100.0).clamp(0.0, 1.0);
            let centre = fin(pc.log("centre"), 800.0).clamp(20.0, sr * 0.45);
            let half = fin(pc.lin("range"), 2.0).clamp(0.0, 8.0) * 0.5 * depth;
            let fb = (fin(pc.lin("feedback"), 0.0) / 100.0).clamp(-0.95, 0.95);
            let lead = fin(pc.lin("stereoPhase"), 90.0) / 360.0;
            let mix = (fin(pc.lin("mix"), 50.0) / 100.0).clamp(0.0, 1.0);
            for (j, fr) in frames_of(buf, &pc).iter_mut().enumerate() {
                let t = start + (pc.start + j) as f64 / sr;
                let phase = (lfo_rate * t).rem_euclid(1.0);
                let x = [sane(fr[0]), sane(fr[1])];
                let mut out = [0.0f32; 2];
                for ch in 0..2 {
                    let ph = if ch == 1 { phase + lead } else { phase };
                    let f = (centre * (half * (TAU * ph).sin()).exp2()).clamp(20.0, sr * 0.45);
                    let k = (PI * f / sr).tan();
                    let a = (k - 1.0) / (k + 1.0);
                    let mut v = x[ch] + fb * last[ch];
                    for s in state[ch][..n].iter_mut() {
                        let y = a * v + *s;
                        *s = flush(v - a * y);
                        v = y;
                    }
                    last[ch] = flush(v);
                    out[ch] = (x[ch] * (1.0 - mix) + v * mix) as f32;
                }
                *fr = out;
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Wah-Wah
// ---------------------------------------------------------------------------------------------

/// The `mode` popup (append-only: the index is stored).
pub const WAH_MODES: [&str; 2] = ["LFO", "Envelope"];

/// The envelope follower of the auto-wah (ms).
const WAH_ATTACK_MS: f64 = 5.0;
const WAH_RELEASE_MS: f64 = 100.0;
/// The level range (dB) over which the auto-wah opens: it is fully open at the sensitivity and
/// fully closed this far below it.
const WAH_SPAN_DB: f64 = 30.0;

/// Where in the sweep (0 = `low`, 1 = `high`) an envelope of `env_db` puts the filter.
fn wah_envelope_position(env_db: f64, sensitivity_db: f64) -> f64 {
    ((env_db - sensitivity_db) / WAH_SPAN_DB + 1.0).clamp(0.0, 1.0)
}

/// `ec.audio.wah`: a band-pass state-variable filter (0 dB at its centre) whose centre sweeps from
/// `low` to `high` in log frequency, driven by an LFO of the absolute layer time or by the input's
/// level (auto-wah). `depth` scales the sweep around the middle of the range.
pub struct Wah;

impl RackEffect for Wah {
    fn spec(&self) -> EffectSpec {
        spec(
            WAH_ID,
            "Wah-Wah",
            vec![
                p("mode", "Mode", Value::Enum(0), popup(&WAH_MODES)),
                p("rate", "Rate (Hz)", num(1.5), slider(0.0, 10.0, 0.05, 5.0, 2)),
                p("depth", "Depth (%)", num(80.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
                p("low", "Low (Hz)", num(350.0), slider(100.0, 2000.0, 100.0, 2000.0, 0)),
                p("high", "High (Hz)", num(2200.0), slider(500.0, 8000.0, 500.0, 8000.0, 0)),
                p("resonance", "Resonance (Q)", num(3.0), slider(0.5, 20.0, 0.5, 20.0, 2)),
                p("sensitivity", "Sensitivity (dB)", num(-12.0), slider(-60.0, 0.0, -60.0, 0.0, 1)),
                p("stereoPhase", "Stereo Phase (degrees)", num(0.0), slider(0.0, 360.0, 0.0, 360.0, 0)),
                p("mix", "Mix (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            ],
        )
    }

    /// The band-pass at its lowest centre rings down, and the follower (envelope mode) needs nine
    /// release time constants.
    fn preroll(&self, p: &Params, _rate: u32) -> f64 {
        let low = fin(p.f("low"), 350.0).clamp(20.0, 20_000.0);
        let q = fin(p.f("resonance"), 3.0).clamp(0.5, 20.0);
        let env = if p.e("mode") == 1 { 9.0 * WAH_RELEASE_MS / 1000.0 } else { 0.0 };
        settle_seconds(low, q) + env
    }

    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, start: f64) {
        let Some(first) = steps.first() else { return };
        if rate == 0 {
            return;
        }
        let sr = f64::from(rate);
        let lfo_rate = fin(first.params.f("rate"), 1.5).clamp(0.0, 20.0);
        let (attack, release) = (smoothing(WAH_ATTACK_MS, sr), smoothing(WAH_RELEASE_MS, sr));
        let mut filters = [Svf::default(); 2];
        let mut env = 0.0f64;
        let frames = buf.len() / 2;
        pieces(steps, frames, |pc| {
            let envelope = pc.held().e("mode") == 1;
            let depth = (fin(pc.lin("depth"), 80.0) / 100.0).clamp(0.0, 1.0);
            let mut low = fin(pc.log("low"), 350.0).clamp(20.0, sr * 0.45);
            let mut high = fin(pc.log("high"), 2200.0).clamp(20.0, sr * 0.45);
            if low > high {
                std::mem::swap(&mut low, &mut high);
            }
            let octaves = (high / low).log2();
            let q = fin(pc.lin("resonance"), 3.0).clamp(0.5, 20.0);
            let sens = fin(pc.lin("sensitivity"), -12.0).clamp(-60.0, 0.0);
            let lead = fin(pc.lin("stereoPhase"), 0.0) / 360.0;
            let mix = (fin(pc.lin("mix"), 100.0) / 100.0).clamp(0.0, 1.0);
            for (j, fr) in frames_of(buf, &pc).iter_mut().enumerate() {
                let x = [sane(fr[0]), sane(fr[1])];
                let level = x[0].abs().max(x[1].abs());
                env = flush(level + (if level > env { attack } else { release }) * (env - level));
                let mut out = [0.0f32; 2];
                for ch in 0..2 {
                    // Position in the sweep, 0 (low) … 1 (high).
                    let m = if envelope {
                        wah_envelope_position(lin_to_db(env), sens)
                    } else {
                        let t = start + (pc.start + j) as f64 / sr;
                        let ph = (lfo_rate * t).rem_euclid(1.0) + if ch == 1 { lead } else { 0.0 };
                        0.5 + 0.5 * (TAU * ph).sin()
                    };
                    let pos = 0.5 + depth * (m - 0.5);
                    filters[ch].set(SvfMode::BandPass, sr, low * (octaves * pos).exp2(), q);
                    let wet = filters[ch].tick(x[ch]);
                    out[ch] = (x[ch] * (1.0 - mix) + wet * mix) as f32;
                }
                *fr = out;
            }
        });
    }
}

#[cfg(test)]
#[path = "audio_fx2_tests.rs"]
mod tests;

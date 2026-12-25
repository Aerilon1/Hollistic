//! **Convolution Reverb** (`ec.audio.convreverb`, cached class): the input convolved with an impulse response by a
//! uniform partitioned FFT convolution (1024-sample partitions on [`crate::audio_stft::RealFft`]).
//!
//! The built-in rooms are **procedural** (seeded, filtered noise under an exponential decay with a
//! few early reflections, rendered here: no recorded assets): Room 0.6 s, Hall 2.4 s, Plate 1.6 s
//! (RT60). `Layer` uses any audio layer of the comp as the impulse response (its audio switch may
//! be off): the processed-audio cache reads that layer's audio from its In point
//! ([`CachedAudio::aux_layer`]) and keys the entries by it. Every impulse response is filtered
//! (`lowCut` / `highCut`), normalised to unit energy, scaled by `irGain` and delayed by
//! `predelay`. `mix` (dry / wet) is live.

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use rustfft::num_complex::Complex;

use crate::audio_dsp::{Svf, SvfMode};
use crate::audio_rack::cached::{AudioJob, CachedAudio};
use crate::audio_rack::{RackEffect, Step, passthrough, pieces};
use crate::audio_stft::RealFft;
use crate::{EffectSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.audio.convreverb";

/// The `ir` popup (append-only: the index is stored).
pub const IRS: [&str; 4] = ["Room", "Hall", "Plate", "Layer"];
/// The `ir` index that reads the `irLayer` layer.
pub const IR_LAYER: u32 = 3;
/// RT60 (seconds) of the built-in rooms.
pub const RT60: [f64; 3] = [0.6, 2.4, 1.6];
/// The longest impulse response read from a layer (seconds).
pub const LAYER_IR_SECONDS: f64 = 8.0;
/// Partition length of the convolution.
pub const PARTITION: usize = 1024;

#[inline]
fn fin(v: f64, default: f64) -> f64 {
    if v.is_finite() { v } else { default }
}

/// `ec.audio.convreverb`.
pub struct ConvReverb;

pub static CONV_REVERB: ConvReverb = ConvReverb;

impl RackEffect for ConvReverb {
    fn spec(&self) -> EffectSpec {
        EffectSpec {
            id: ID,
            name: "Convolution Reverb",
            category: "Audio",
            params: vec![
                p("ir", "Impulse Response", Value::Enum(0), popup(&IRS)),
                p("irLayer", "Impulse Response Layer", Value::Layer(None), ParamUi::Layer),
                p("predelay", "Pre-delay (ms)", num(0.0), slider(0.0, 500.0, 0.0, 200.0, 1)),
                p("irGain", "Impulse Response Gain (dB)", num(0.0), slider(-24.0, 12.0, -24.0, 12.0, 1)),
                p("lowCut", "Low Cut (Hz)", num(0.0), slider(0.0, 2000.0, 0.0, 1000.0, 0)),
                p("highCut", "High Cut (Hz)", num(20000.0), slider(1000.0, 20000.0, 1000.0, 20000.0, 0)),
                p("mix", "Mix (%)", num(30.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            ],
            render: passthrough,
            gpu: false,
            float: true,
        }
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

/// Seconds of impulse response `p` asks for (before the pre-delay).
fn ir_seconds(p: &Params) -> f64 {
    match p.e("ir") {
        IR_LAYER => LAYER_IR_SECONDS,
        k => RT60.get(k as usize).copied().unwrap_or(RT60[0]) * 1.2,
    }
}

fn predelay_frames(p: &Params, rate: u32) -> usize {
    (fin(p.f("predelay"), 0.0).clamp(0.0, 500.0) / 1000.0 * f64::from(rate)).round() as usize
}

/// A xorshift noise source in −1 … 1.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

/// The built-in impulse response `kind` (0 Room, 1 Hall, 2 Plate) at `rate`, one channel per
/// side, unnormalised: the same samples on every run.
pub fn builtin_ir(kind: usize, rate: u32) -> [Vec<f64>; 2] {
    let kind = kind.min(2);
    let sr = f64::from(rate.max(1));
    let rt = RT60[kind];
    let len = (rt * 1.2 * sr).ceil() as usize;
    // Colour (low-pass of the noise) and early reflections (ms, gain) per room.
    let cut = [6000.0, 5000.0, 9000.0][kind];
    let early: &[(f64, f64)] = match kind {
        0 => &[(4.0, 0.9), (7.0, 0.7), (11.0, 0.55), (17.0, 0.4)],
        1 => &[(13.0, 0.8), (21.0, 0.6), (31.0, 0.45), (43.0, 0.35)],
        _ => &[],
    };
    let decay = (1000f64).ln() / rt;
    let mut out = [Vec::with_capacity(len), Vec::with_capacity(len)];
    for (c, ch) in out.iter_mut().enumerate() {
        let mut n = Noise(0x5EED_0000 + (kind as u64) * 17 + c as u64 * 7919);
        let mut lp = Svf::new(SvfMode::LowPass, sr, cut, std::f64::consts::FRAC_1_SQRT_2);
        for i in 0..len {
            let t = i as f64 / sr;
            ch.push(lp.tick(n.next()) * (-decay * t).exp() * 0.1);
        }
        for (k, (ms, g)) in early.iter().enumerate() {
            // Each side's reflections arrive a little apart.
            let at = ((ms + c as f64 * 1.3 * (k as f64 + 1.0)) / 1000.0 * sr).round() as usize;
            if let Some(v) = ch.get_mut(at) {
                *v += g * (-decay * at as f64 / sr).exp() * if k % 2 == 0 { 1.0 } else { -1.0 };
            }
        }
    }
    out
}

/// The impulse response `p` asks for at `rate` (`aux`: the IR layer's interleaved stereo audio),
/// filtered, normalised to unit energy (the louder side), scaled and pre-delayed. `None`: Layer
/// with no layer audio.
pub fn impulse_response(p: &Params, rate: u32, aux: Option<&[f32]>) -> Option<[Vec<f64>; 2]> {
    let sr = f64::from(rate.max(1));
    let mut ir = match p.e("ir") {
        IR_LAYER => {
            let a = aux.filter(|a| a.len() >= 2)?;
            let max = (LAYER_IR_SECONDS * sr) as usize;
            let mut ch = [Vec::new(), Vec::new()];
            for fr in a.as_chunks::<2>().0.iter().take(max) {
                for c in 0..2 {
                    ch[c].push(if fr[c].is_finite() { f64::from(fr[c]) } else { 0.0 });
                }
            }
            ch
        }
        k => builtin_ir(k as usize, rate),
    };
    let low = fin(p.f("lowCut"), 0.0);
    let high = fin(p.f("highCut"), 20000.0);
    for ch in ir.iter_mut() {
        if low > 1.0 {
            let mut f = Svf::new(SvfMode::HighPass, sr, low, std::f64::consts::FRAC_1_SQRT_2);
            ch.iter_mut().for_each(|v| *v = f.tick(*v));
        }
        // 20 kHz (the default) or above the band: off.
        if high < 19_999.0 && high < sr * 0.45 {
            let mut f = Svf::new(SvfMode::LowPass, sr, high.max(20.0), std::f64::consts::FRAC_1_SQRT_2);
            ch.iter_mut().for_each(|v| *v = f.tick(*v));
        }
    }
    let energy = ir.iter().map(|c| c.iter().map(|v| v * v).sum::<f64>()).fold(0.0, f64::max);
    if energy <= 1e-30 {
        return None;
    }
    let gain = 10f64.powf(fin(p.f("irGain"), 0.0).clamp(-60.0, 24.0) / 20.0) / energy.sqrt();
    let pre = predelay_frames(p, rate);
    Some(ir.map(|c| std::iter::repeat_n(0.0, pre).chain(c.iter().map(|v| v * gain)).collect()))
}

/// `x` convolved with `ir` (causal, the output as long as `x`) by uniform partitioned FFT
/// convolution: partitions of [`PARTITION`] samples, a frequency-domain delay line.
pub fn convolve(x: &[f64], ir: &[f64], cancelled: &dyn Fn() -> bool) -> Option<Vec<f64>> {
    let n = x.len();
    let mut out = vec![0.0f64; n + 2 * PARTITION];
    if ir.is_empty() || n == 0 {
        out.truncate(n);
        return Some(out);
    }
    let fft = RealFft::new(2 * PARTITION);
    let h: Vec<Vec<Complex<f64>>> = ir.chunks(PARTITION).map(|c| fft.forward(c)).collect();
    let parts = h.len();
    let mut fdl: Vec<Vec<Complex<f64>>> = vec![vec![Complex::default(); PARTITION + 1]; parts];
    let mut acc = vec![Complex::default(); PARTITION + 1];
    for (b, block) in x.chunks(PARTITION).enumerate() {
        if b % 64 == 0 && cancelled() {
            return None;
        }
        fdl[b % parts] = fft.forward(block);
        acc.iter_mut().for_each(|a| *a = Complex::default());
        for (j, hj) in h.iter().enumerate() {
            let Some(k) = b.checked_sub(j) else { break };
            let xs = &fdl[k % parts];
            for ((a, xv), hv) in acc.iter_mut().zip(xs).zip(hj) {
                *a += xv * hv;
            }
        }
        let y = fft.inverse(&acc);
        let at = b * PARTITION;
        for (o, v) in out[at..].iter_mut().zip(&y) {
            *o += v;
        }
    }
    out.truncate(n);
    Some(out)
}

impl CachedAudio for ConvReverb {
    fn version(&self) -> u32 {
        1
    }
    fn key_params(&self) -> &'static [&'static str] {
        &["ir", "irLayer", "predelay", "irGain", "lowCut", "highCut"]
    }
    /// The impulse response's length and the pre-delay (in whole hundredths of a second).
    fn context(&self, p: &Params, _: u32) -> f64 {
        ((ir_seconds(p) + fin(p.f("predelay"), 0.0).clamp(0.0, 500.0) / 1000.0) * 100.0).ceil() / 100.0
    }
    fn aux_layer(&self, p: &Params) -> Option<&'static str> {
        (p.e("ir") == IR_LAYER).then_some("irLayer")
    }
    fn aux_seconds(&self, _: &Params) -> f64 {
        LAYER_IR_SECONDS
    }
    fn render(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String> {
        self.render_aux(job, input, rate, steps, None)
    }
    fn render_aux(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step], aux: Option<&[f32]>) -> Result<Vec<f32>, String> {
        let p = steps.first().map(|s| s.params.clone()).unwrap_or_default();
        // No impulse response (no layer chosen, a silent one): the wet signal is the dry one.
        let Some(ir) = impulse_response(&p, rate, aux) else { return Ok(input.to_vec()) };
        let mut wet = vec![0.0f32; input.len()];
        for c in 0..2 {
            let x: Vec<f64> = input.iter().skip(c).step_by(2).map(|v| if v.is_finite() { f64::from(*v) } else { 0.0 }).collect();
            let y = convolve(&x, &ir[c], &|| job.cancelled()).ok_or_else(|| "cancelled".to_string())?;
            for (i, v) in y.iter().enumerate() {
                if let Some(o) = wet.get_mut(2 * i + c) {
                    *o = *v as f32;
                }
            }
            job.progress(0.5 * (c + 1) as f32);
        }
        Ok(wet)
    }
    /// `mix` % of the reverb over the dry signal (0: the dry input, bit for bit).
    fn mix(&self, dry: &[f32], wet: &[f32], steps: &[Step], out: &mut [f32]) {
        let frames = out.len() / 2;
        pieces(steps, frames, |pc| {
            let m = (fin(pc.lin("mix"), 30.0).clamp(0.0, 100.0) / 100.0) as f32;
            for i in pc.start * 2..pc.end * 2 {
                let (Some(d), Some(w), Some(o)) = (dry.get(i), wet.get(i), out.get_mut(i)) else { continue };
                *o = if m == 0.0 { *d } else { d * (1.0 - m) + w * m };
            }
        });
    }
}

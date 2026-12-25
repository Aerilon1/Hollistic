//! **Pitch Shift** (`ec.audio.pitch`, cached class): moves the sound by `semitones` + `cents`
//! without changing its length. A phase vocoder stretches time by the pitch ratio `r` with
//! identity phase locking (each spectral peak's neighbours keep their phase offsets to it, so
//! voices don't go "phasey"), then `effectcraft_resample` resamples by `1 / r` back to the
//! original length. The ratio is taken as `F / 2000` (`F` whole, about 0.9 cent steps) so the
//! resampler's rational filter stays table-driven. At 0 semitones and 0 cents the input passes
//! through untouched. Chunks crossfade at their seams ([`Seam::Crossfade`]): a vocoder's phases
//! don't settle, so a cropped seam would click.

use std::f64::consts::{PI, TAU};

use effectcraft_keyframe::Value;
use rustfft::num_complex::Complex;

use crate::audio_rack::cached::{AudioJob, CachedAudio, Seam};
use crate::audio_rack::{RackEffect, Step, passthrough};
use crate::audio_stft::RealFft;
use crate::{EffectSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.audio.pitch";
/// The `quality` popup (append-only: the index is stored) and its frame size at 48 kHz.
pub const QUALITIES: [&str; 2] = ["Normal", "High"];
const FRAME_48K: [usize; 2] = [2048, 4096];
/// The ratio's denominator (see the module docs).
pub const RATIO_DEN: u32 = 2000;
/// The seam crossfade (ms).
pub const SEAM_MS: u32 = 20;

#[inline]
fn fin(v: f64, default: f64) -> f64 {
    if v.is_finite() { v } else { default }
}

/// The pitch ratio of `p` as `F / RATIO_DEN` (F = [`RATIO_DEN`]: no shift).
pub fn ratio_num(p: &Params) -> u32 {
    let st = fin(p.f("semitones"), 0.0).clamp(-24.0, 24.0) + fin(p.f("cents"), 0.0).clamp(-100.0, 100.0) / 100.0;
    (f64::from(RATIO_DEN) * (st / 12.0).exp2()).round().clamp(1.0, f64::from(RATIO_DEN) * 8.0) as u32
}

/// `ec.audio.pitch`.
pub struct PitchShift;

pub static PITCH_SHIFT: PitchShift = PitchShift;

impl RackEffect for PitchShift {
    fn spec(&self) -> EffectSpec {
        EffectSpec {
            id: ID,
            name: "Pitch Shift",
            category: "Audio",
            params: vec![
                p("semitones", "Semitones", num(0.0), slider(-24.0, 24.0, -12.0, 12.0, 0)),
                p("cents", "Cents", num(0.0), slider(-100.0, 100.0, -100.0, 100.0, 0)),
                p("quality", "Quality", Value::Enum(0), popup(&QUALITIES)),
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

/// The frame size for `quality` at `rate` (even, scaled from 48 kHz).
fn frame_size(quality: u32, rate: u32) -> usize {
    let base = FRAME_48K.get(quality as usize).copied().unwrap_or(FRAME_48K[0]);
    ((base as f64 * f64::from(rate.max(1)) / 48_000.0).round() as usize).max(256).next_multiple_of(4)
}

/// `x` stretched in time by `r` (longer for `r > 1`) at its pitch: a phase vocoder with identity
/// phase locking, frames of `size` (Hann analysis and synthesis), synthesis hop `size / 4`.
pub fn stretch(x: &[f64], r: f64, size: usize, cancelled: &dyn Fn() -> bool) -> Option<Vec<f64>> {
    let size = size.max(16).next_multiple_of(4);
    let hs = size / 4;
    let out_len = (x.len() as f64 * r).ceil() as usize;
    let fft = RealFft::new(size);
    let bins = size / 2 + 1;
    let win: Vec<f64> = (0..size).map(|n| 0.5 - 0.5 * (TAU * n as f64 / size as f64).cos()).collect();
    // Σ w² over the overlapping synthesis frames (Hann² at a quarter hop: 1.5).
    let norm: f64 = (0..size).step_by(hs).map(|n| win[n] * win[n]).sum::<f64>().max(1e-9);
    let omega: Vec<f64> = (0..bins).map(|k| TAU * k as f64 / size as f64).collect();
    let mut y = vec![0.0f64; out_len + size];
    let mut prev_phase = vec![0.0f64; bins];
    let mut synth = vec![0.0f64; bins];
    let mut prev_pos: Option<i64> = None;
    let lead = (size / hs) as i64;
    let mut frame = vec![0.0f64; size];
    let mut m = -lead + 1;
    loop {
        let ps = m * hs as i64;
        if ps >= out_len as i64 {
            break;
        }
        if m.rem_euclid(256) == 0 && cancelled() {
            return None;
        }
        // The analysis frame for synthesis frame m: its centre at the synthesis centre / r (whole
        // samples), so the sound stays where it was in time once resampled by 1 / r.
        // `m · ha` aligned the frame starts: half a frame × (1 / r − 1) late.
        let pa = ((ps as f64 + size as f64 / 2.0) / r - size as f64 / 2.0).round() as i64;
        for (n, f) in frame.iter_mut().enumerate() {
            let i = pa + n as i64;
            *f = usize::try_from(i).ok().and_then(|i| x.get(i)).copied().unwrap_or(0.0) * win[n];
        }
        let spec = fft.forward(&frame);
        let mag: Vec<f64> = spec.iter().map(|c| c.norm()).collect();
        let phase: Vec<f64> = spec.iter().map(|c| c.arg()).collect();
        match prev_pos {
            None => synth.copy_from_slice(&phase),
            Some(pp) => {
                let da = (pa - pp).max(1) as f64;
                // Peaks: local maxima over ±2 bins; each bin follows its nearest peak.
                let peaks: Vec<usize> = (0..bins)
                    .filter(|k| {
                        let v = mag[*k];
                        (k.saturating_sub(2)..(*k + 3).min(bins)).all(|j| j == *k || mag[j] < v || (mag[j] == v && j > *k))
                    })
                    .collect();
                let mut advanced = synth.clone();
                for &k in &peaks {
                    let dev = phase[k] - prev_phase[k] - omega[k] * da;
                    let dev = dev - TAU * (dev / TAU).round();
                    let inst = omega[k] + dev / da;
                    advanced[k] = synth[k] + inst * hs as f64;
                }
                if peaks.is_empty() {
                    for k in 0..bins {
                        let dev = phase[k] - prev_phase[k] - omega[k] * da;
                        let dev = dev - TAU * (dev / TAU).round();
                        advanced[k] = synth[k] + (omega[k] + dev / da) * hs as f64;
                    }
                } else {
                    let mut pi = 0usize;
                    for k in 0..bins {
                        while pi + 1 < peaks.len() && (peaks[pi + 1] as i64 - k as i64).abs() < (peaks[pi] as i64 - k as i64).abs() {
                            pi += 1;
                        }
                        let pk = peaks[pi];
                        if pk != k {
                            advanced[k] = advanced[pk] + (phase[k] - phase[pk]);
                        }
                    }
                }
                // Keep the accumulators small (they only matter modulo 2π).
                for (s, a) in synth.iter_mut().zip(&advanced) {
                    *s = a - TAU * (a / TAU).floor();
                }
            }
        }
        prev_phase.copy_from_slice(&phase);
        prev_pos = Some(pa);
        let ys: Vec<Complex<f64>> = mag.iter().zip(&synth).map(|(a, ph)| Complex::from_polar(*a, *ph)).collect();
        let out = fft.inverse(&ys);
        for (n, v) in out.iter().enumerate() {
            let i = ps + n as i64;
            if let Some(o) = usize::try_from(i).ok().and_then(|i| y.get_mut(i)) {
                *o += v * win[n] / norm;
            }
        }
        m += 1;
    }
    y.truncate(out_len);
    Some(y)
}

/// One channel shifted by `F / RATIO_DEN` (the length before the final trim to the input's).
pub fn shift_channel(x: &[f64], f: u32, size: usize, cancelled: &dyn Fn() -> bool) -> Option<Vec<f32>> {
    let r = f64::from(f) / f64::from(RATIO_DEN);
    let st = stretch(x, r, size, cancelled)?;
    let st: Vec<f32> = st.iter().map(|v| *v as f32).collect();
    Some(effectcraft_resample::resample(&st, f, RATIO_DEN))
}

impl CachedAudio for PitchShift {
    fn version(&self) -> u32 {
        2 // 2: the timing fix (frames centred)
    }
    fn key_params(&self) -> &'static [&'static str] {
        &["semitones", "cents", "quality"]
    }
    fn context(&self, _: &Params, _: u32) -> f64 {
        0.25
    }
    fn seam(&self) -> Seam {
        Seam::Crossfade(SEAM_MS)
    }
    fn render(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String> {
        let p = steps.first().map(|s| s.params.clone()).unwrap_or_default();
        let f = ratio_num(&p);
        if f == RATIO_DEN {
            return Ok(input.to_vec());
        }
        let size = frame_size(p.e("quality"), rate);
        let frames = input.len() / 2;
        let mut out = vec![0.0f32; frames * 2];
        for c in 0..2 {
            let x: Vec<f64> = input.iter().skip(c).step_by(2).map(|v| if v.is_finite() { f64::from(*v) } else { 0.0 }).collect();
            let y = shift_channel(&x, f, size, &|| job.cancelled()).ok_or_else(|| "cancelled".to_string())?;
            for (i, v) in y.iter().take(frames).enumerate() {
                out[2 * i + c] = *v;
            }
            job.progress(0.5 * (c + 1) as f32);
        }
        Ok(out)
    }
}

/// The crossfade weights at `t` (0 … 1) of a seam: (outgoing, incoming), a raised cosine whose
/// weights sum to 1. The two chunks carry the same sound with phases that mostly agree, so an
/// equal-power fade (for unrelated signals) would swell by up to 3 dB at the seam.
pub fn seam_weights(t: f64) -> (f64, f64) {
    let a = t.clamp(0.0, 1.0) * PI / 2.0;
    (a.cos().powi(2), a.sin().powi(2))
}

#[cfg(test)]
#[path = "tests_audio_pitch.rs"]
mod tests;

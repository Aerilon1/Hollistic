//! `effectcraft-cli audio-isolate bench`:
//! the installed voice separators side by side on generated material, through the ML worker
//! `ai-check` finds (next to the CLI, or `EFFECTCRAFT_ML_WORKER`). Never downloads a model.
//!
//! The paths ([`PATHS`]): `fast` (DeepFilterNet3 alone: Voice Isolation Fast), `music` (the
//! HTDemucs vocals network alone: Voice Isolation Music; sent without a mode, which every worker
//! now runs the same way as `music`), `best` (the network, then the worker's second stage:
//! Best; DeepFilterNet3 in earlier versions, ClearVoice's denoiser since),
//! `clearvoice` (ClearVoice MossFormer2 SE 48K on the mix: the worker's `enhance`, denoise only)
//! and `music_cv` (the network, then ClearVoice: a candidate second stage for Best).
//!
//! The material (48 kHz mono; every take and bed is seeded, so a rerun mixes the same):
//! - **music**: each clean take (`--clean`, speech) over a sustained-chord bed ([`chord_bed`]) and
//!   each `--music` file (the `beat_bed.wav`) at [`MUSIC_SNRS`];
//! - **noise**: each take over pink noise ([`pink`]), babble made of the other takes ([`babble`])
//!   and room tone ([`room_tone`]) at [`NOISE_SNRS`];
//! - **sung**: a generated sung line ([`sung_line`]: a pitched, vibrato voice with breath) over
//!   the same music beds at [`MUSIC_SNRS`].
//!
//! Each output is scored against the clean voice ([`score`]): SI-SDR, the voice left in Output
//! Background ([`leak_db`]), spectral flatness ([`flatness`]) and the 3-8 kHz share against the
//! clean voice's ([`hf_db`], a dulled voice reads below 0). `--clip FILE` (a movie or a WAV,
//! read only) adds the reference-free numbers of one real recording ([`clip_score`]).

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use effectcraft_aibridge::sched::Sched;
use effectcraft_aibridge::worker::MlHost;
use effectcraft_effects::audio_spectrum::Spectrum;
use effectcraft_ml_protocol::{EnhanceParams, SeparateParams};
use serde_json::json;

use super::audio_isolate::{Wav, make_mix, read_wav, si_sdr, write_wav};
use super::{Args, Failure, write_line};

pub const USAGE: &str = "usage: effectcraft-cli audio-isolate bench --clean DIR --out DIR [--music DIR] [--seconds S] [--clip FILE] [--clip-start S] [--clip-seconds S] [--only PATH,...]";

/// The rate everything is mixed and scored at.
pub const RATE: u32 = 48_000;
/// The paths in table order (`input` is the mix itself).
pub const PATHS: [&str; 6] = ["input", "fast", "music", "best", "clearvoice", "music_cv"];
/// Voice-to-bed ratios (dB) over music.
pub const MUSIC_SNRS: [f64; 3] = [0.0, -6.0, -12.0];
/// Voice-to-noise ratios (dB) in noise.
pub const NOISE_SNRS: [f64; 3] = [6.0, 0.0, -6.0];
/// The longest stretch of a clean take used (seconds; `--seconds`).
pub const TAKE_SECONDS: f64 = 20.0;
/// The STFT the spectral numbers use (at [`RATE`]).
pub const FRAME: usize = 2048;
/// Frames whose reference energy is within this many dB of the loudest count as voiced.
pub const VOICED_DB: f64 = 30.0;
/// The band the spectral numbers look at (Hz): the takes are 16 kHz recordings.
pub const BAND: (f64, f64) = (100.0, 8_000.0);
/// The upper band of [`hf_db`] (Hz).
pub const HIGH: (f64, f64) = (3_000.0, 8_000.0);
/// What a number below every real one reads (dB).
pub const FLOOR_DB: f64 = -100.0;

// ---------------------------------------------------------------- generated material

/// A seeded xorshift; `unit()` is uniform in [−1, 1).
struct Rng(u64);

impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn rms(x: &[f64]) -> f64 {
    if x.is_empty() { 0.0 } else { (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt() }
}

/// `x` scaled to RMS `level`.
fn at_level(mut x: Vec<f64>, level: f64) -> Vec<f64> {
    let r = rms(&x);
    if r > 0.0 {
        x.iter_mut().for_each(|v| *v *= level / r);
    }
    x
}

/// `n` samples of pink noise (Paul Kellet's filter on seeded white noise), RMS 0.1.
pub fn pink(n: usize, seed: u64) -> Vec<f64> {
    let mut r = Rng(seed | 1);
    let mut b = [0.0f64; 7];
    let x = (0..n)
        .map(|_| {
            let w = r.unit();
            b[0] = 0.99886 * b[0] + w * 0.0555179;
            b[1] = 0.99332 * b[1] + w * 0.0750759;
            b[2] = 0.96900 * b[2] + w * 0.1538520;
            b[3] = 0.86650 * b[3] + w * 0.3104856;
            b[4] = 0.55000 * b[4] + w * 0.5329522;
            b[5] = -0.7616 * b[5] - w * 0.0168980;
            let y = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
            b[6] = w * 0.115926;
            y
        })
        .collect();
    at_level(x, 0.1)
}

/// `n` samples of room tone: a low rumble (brown noise, low-passed), a faint broadband hiss and a
/// 60 Hz hum with its harmonics, RMS 0.1.
pub fn room_tone(n: usize, seed: u64) -> Vec<f64> {
    let mut r = Rng(seed | 1);
    let hiss = pink(n, seed ^ 0x5eed);
    let (mut brown, mut lp) = (0.0f64, 0.0f64);
    let k = 1.0 - (-std::f64::consts::TAU * 200.0 / f64::from(RATE)).exp();
    let rumble: Vec<f64> = (0..n)
        .map(|_| {
            brown = 0.995 * brown + 0.05 * r.unit();
            lp += k * (brown - lp);
            lp
        })
        .collect();
    let rumble = at_level(rumble, 0.08);
    let x = (0..n)
        .map(|i| {
            let t = i as f64 / f64::from(RATE);
            let hum: f64 = [(60.0, 0.02), (120.0, 0.012), (180.0, 0.006)].iter().map(|(f, a)| a * (std::f64::consts::TAU * f * t).sin()).sum();
            rumble.get(i).copied().unwrap_or(0.0) + 0.25 * hiss.get(i).copied().unwrap_or(0.0) + hum
        })
        .collect();
    at_level(x, 0.1)
}

/// `n` samples of babble: four talkers made of the takes other than `own` (with one take, its
/// own time-reversed copies), each looped from a seeded offset, every other one time-reversed;
/// RMS 0.1.
pub fn babble(takes: &[Vec<f64>], own: usize, n: usize, seed: u64) -> Vec<f64> {
    let others: Vec<&Vec<f64>> = takes.iter().enumerate().filter(|(i, t)| *i != own && !t.is_empty()).map(|(_, t)| t).collect();
    let alone = others.is_empty();
    let pool: Vec<&Vec<f64>> = if alone { takes.get(own).into_iter().collect() } else { others };
    let mut r = Rng(seed | 1);
    let mut out = vec![0.0f64; n];
    for (talker, gain) in [1.0, 0.8, 0.7, 0.6].iter().enumerate() {
        let Some(src) = pool.get(talker % pool.len().max(1)) else { continue };
        if src.is_empty() {
            continue;
        }
        let reversed = alone || talker % 2 == 1;
        let off = ((r.unit() + 1.0) * 0.5 * src.len() as f64) as usize;
        for (i, o) in out.iter_mut().enumerate() {
            let j = (off + i) % src.len();
            let j = if reversed { src.len() - 1 - j } else { j };
            *o += gain * src.get(j).copied().unwrap_or(0.0);
        }
    }
    at_level(out, 0.1)
}

/// The frequency (Hz) of MIDI note `m`.
fn hz(m: f64) -> f64 {
    440.0 * 2f64.powf((m - 69.0) / 12.0)
}

/// `n` samples of a sustained-chord bed: Cmaj7, Am7, Fmaj7, G6 (4 s each, 0.5 s crossfades), each
/// note as a pair of slightly detuned tones with harmonics to 8 kHz at 1/h, and the root an
/// octave down; RMS 0.1. No percussion: the voice has nothing to hide behind but held notes.
pub fn chord_bed(n: usize) -> Vec<f64> {
    const CHORDS: [[f64; 5]; 4] =
        [[48.0, 60.0, 64.0, 67.0, 71.0], [45.0, 57.0, 60.0, 64.0, 67.0], [41.0, 57.0, 60.0, 64.0, 65.0], [43.0, 55.0, 59.0, 62.0, 64.0]];
    let rate = f64::from(RATE);
    let len = (4.0 * rate) as usize;
    let fade = (0.5 * rate) as usize;
    let mut x = vec![0.0f64; n];
    let mut start = 0usize;
    let mut c = 0usize;
    while start < n {
        let Some(chord) = CHORDS.get(c % CHORDS.len()) else { break };
        let end = (start + len + fade).min(n);
        for (i, o) in x.iter_mut().enumerate().take(end).skip(start) {
            let j = i - start;
            let env = (j as f64 / fade as f64).min(1.0) * ((start + len + fade).saturating_sub(i) as f64 / fade as f64).min(1.0);
            let t = i as f64 / rate;
            let mut s = 0.0;
            for m in chord {
                for detune in [-0.03, 0.03] {
                    let f = hz(m + detune);
                    let mut h = 1.0;
                    while f * h < BAND.1 {
                        s += (std::f64::consts::TAU * f * h * t + h).sin() / h;
                        h += 1.0;
                    }
                }
            }
            *o += env * s;
        }
        start += len;
        c += 1;
    }
    at_level(x, 0.1)
}

/// The formants (Hz) and bandwidths of a sung vowel.
fn vowel(v: usize) -> [(f64, f64, f64); 3] {
    match v % 5 {
        0 => [(800.0, 80.0, 1.0), (1150.0, 90.0, 0.5), (2900.0, 120.0, 0.25)],  // a
        1 => [(400.0, 60.0, 1.0), (1600.0, 80.0, 0.35), (2700.0, 120.0, 0.25)], // e
        2 => [(300.0, 50.0, 1.0), (2300.0, 100.0, 0.3), (3000.0, 120.0, 0.3)],  // i
        3 => [(450.0, 70.0, 1.0), (800.0, 80.0, 0.45), (2830.0, 100.0, 0.15)],  // o
        _ => [(325.0, 50.0, 1.0), (700.0, 60.0, 0.3), (2530.0, 170.0, 0.1)],    // u
    }
}

/// The spectral envelope of vowel `v` at `f` Hz (three resonances over a floor, a singer's
/// formant near 3 kHz).
fn formant_gain(f: f64, v: usize) -> f64 {
    let peaks: f64 = vowel(v).iter().map(|(c, bw, a)| a / (1.0 + ((f - c) / (0.5 * bw)).powi(2))).sum();
    let singer = 0.2 / (1.0 + ((f - 3_000.0) / 250.0).powi(2));
    0.02 + peaks + singer
}

/// A generated sung line (`seconds` long, 48 kHz): a twelve-note melody (A3 to G4, 0.8 s notes,
/// legato glides, a 5.5 Hz vibrato after each onset), a harmonic voice shaped by changing vowels,
/// breath noise under it and a short consonant burst at each note, with a breath between the two
/// phrases. RMS 0.1. A stand-in for a singer (the networks were trained on real ones).
pub fn sung_line(seconds: f64, seed: u64) -> Vec<f64> {
    const NOTES: [f64; 12] = [57.0, 60.0, 62.0, 64.0, 67.0, 64.0, 62.0, 60.0, 62.0, 64.0, 65.0, 67.0];
    let rate = f64::from(RATE);
    let n = (seconds.max(0.5) * rate) as usize;
    let note = 0.8 * rate;
    let mut r = Rng(seed | 1);
    let (mut phase, mut hp_prev, mut hp) = (0.0f64, 0.0f64, 0.0f64);
    let a_hp = (-std::f64::consts::TAU * 2_000.0 / rate).exp();
    let x: Vec<f64> = (0..n)
        .map(|i| {
            let k = (i as f64 / note) as usize;
            // The breath between the phrases: note 6 is a rest.
            let idx = k % 13;
            let within = i as f64 - k as f64 * note;
            let w = r.unit();
            hp = a_hp * (hp + w - hp_prev);
            hp_prev = w;
            if idx == 6 {
                let env = (within / note * std::f64::consts::PI).sin();
                return 0.05 * env * hp;
            }
            let m = NOTES.get(if idx > 6 { idx - 1 } else { idx }).copied().unwrap_or(60.0);
            let prev = NOTES.get(if idx > 7 { idx - 2 } else { idx.saturating_sub(1) }).copied().unwrap_or(m);
            let glide = (within / (0.06 * rate)).min(1.0);
            let vib = if within > 0.25 * rate { 0.4 * (std::f64::consts::TAU * 5.5 * i as f64 / rate).sin() } else { 0.0 };
            let f0 = hz(prev + (m - prev) * glide + vib);
            phase += f0 / rate;
            let v = idx;
            let mut s = 0.0;
            let mut h = 1.0;
            while f0 * h < 9_000.0 {
                s += formant_gain(f0 * h, v) * (std::f64::consts::TAU * phase * h).sin() / h.powf(0.6);
                h += 1.0;
            }
            let att = (within / (0.04 * rate)).min(1.0) * ((note - within) / (0.04 * rate)).min(1.0);
            let consonant = if within < 0.03 * rate { 0.4 * hp } else { 0.0 };
            att * (s + 0.06 * hp) + consonant
        })
        .collect();
    at_level(x, 0.1)
}

// ---------------------------------------------------------------- the metrics

/// The voice left in Output Background (dB, relative to the voice): Background is `mix − est`
/// (as Voice Isolation's mix makes it), and this is the size of its projection on the clean voice.
/// 0 dB: all of the voice stayed in the background; lower is better.
pub fn leak_db(mix: &[f64], est: &[f64], clean: &[f64]) -> f64 {
    let (mut bc, mut cc) = (0.0f64, 0.0f64);
    for (i, c) in clean.iter().enumerate() {
        let b = mix.get(i).copied().unwrap_or(0.0) - est.get(i).copied().unwrap_or(0.0);
        bc += b * c;
        cc += c * c;
    }
    if cc <= 0.0 {
        return FLOOR_DB;
    }
    let a = (bc / cc).abs();
    if a <= 0.0 { FLOOR_DB } else { (20.0 * a.log10()).max(FLOOR_DB) }
}

/// The reference-free leak of a recording without a clean take (dB): the projection of Output
/// Background (`mix − est`) on the voice it was split from, relative to that voice. A voice that
/// is a scaled copy of the mix reads near 0 dB; a clean split reads far below, and so does the
/// mix passed through unchanged (no Background at all): read it beside the voice's level.
pub fn self_leak_db(mix: &[f64], est: &[f64]) -> f64 {
    leak_db(mix, est, est)
}

/// The power spectra (bins in [`BAND`]) of `x`'s Hann-windowed frames (hop `FRAME / 2`).
pub fn frames(x: &[f64]) -> Vec<Vec<f64>> {
    let sp = Spectrum::new(FRAME);
    let (lo, hi) = (sp.bin_of(BAND.0, RATE), sp.bin_of(BAND.1, RATE));
    let win: Vec<f64> = (0..FRAME).map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / FRAME as f64).cos()).collect();
    let mut out = vec![];
    let mut at = 0usize;
    while at + FRAME <= x.len() {
        let w: Vec<f64> = x.get(at..at + FRAME).unwrap_or(&[]).iter().zip(&win).map(|(a, b)| a * b).collect();
        let bins = sp.real_fft(&w);
        out.push(bins.get(lo..=hi).unwrap_or(&[]).iter().map(|c| c.norm_sqr()).collect());
        at += FRAME / 2;
    }
    out
}

/// Which frames of `reference` count as voiced: energy within [`VOICED_DB`] of its loudest.
pub fn voiced(reference: &[Vec<f64>]) -> Vec<bool> {
    let e: Vec<f64> = reference.iter().map(|f| f.iter().sum::<f64>()).collect();
    let top = e.iter().copied().fold(0.0f64, f64::max);
    let floor = top * 10f64.powf(-VOICED_DB / 10.0);
    e.iter().map(|v| top > 0.0 && *v >= floor).collect()
}

/// The mean spectral flatness (geometric over arithmetic mean of the power, 0 … 1) of the
/// frames `mask` keeps. Noise reads near 1, a tone near 0; a voice whose highs were smoothed
/// away reads lower than the clean one, residual noise higher.
pub fn flatness(spectra: &[Vec<f64>], mask: &[bool]) -> Option<f64> {
    let mut sum = 0.0;
    let mut n = 0usize;
    for (f, keep) in spectra.iter().zip(mask) {
        if !keep || f.is_empty() {
            continue;
        }
        let am = f.iter().sum::<f64>() / f.len() as f64;
        if am <= 0.0 {
            continue;
        }
        let gm = (f.iter().map(|p| (p.max(1e-30)).ln()).sum::<f64>() / f.len() as f64).exp();
        sum += gm / am;
        n += 1;
    }
    (n > 0).then(|| sum / n as f64)
}

/// The share of [`HIGH`] in [`BAND`] over the frames `mask` keeps (0 … 1).
pub fn high_share(spectra: &[Vec<f64>], mask: &[bool]) -> Option<f64> {
    let sp = Spectrum::new(FRAME);
    let lo = sp.bin_of(BAND.0, RATE);
    let from = sp.bin_of(HIGH.0, RATE).saturating_sub(lo);
    let (mut hi, mut all) = (0.0f64, 0.0f64);
    for (f, keep) in spectra.iter().zip(mask) {
        if *keep {
            all += f.iter().sum::<f64>();
            hi += f.iter().skip(from).sum::<f64>();
        }
    }
    (all > 0.0).then(|| hi / all)
}

/// The 3-8 kHz share of `est` against `reference`'s (dB, the same frames): below 0 the result
/// is duller than the reference, above it brighter (hiss left in, or highs added).
pub fn hf_db(est: &[Vec<f64>], reference: &[Vec<f64>], mask: &[bool]) -> Option<f64> {
    let (a, b) = (high_share(est, mask)?, high_share(reference, mask)?);
    (a > 0.0 && b > 0.0).then(|| 10.0 * (a / b).log10())
}

/// One path's numbers on one material.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Score {
    pub si_sdr: Option<f64>,
    pub leak_db: Option<f64>,
    pub flatness: Option<f64>,
    pub hf_db: Option<f64>,
    pub seconds: Option<f64>,
    pub error: Option<String>,
}

/// `est`'s numbers against `clean` (the voice under `mix`), on the clean voice's voiced frames.
pub fn score(mix: &[f64], est: &[f64], clean: &[f64]) -> Score {
    let (fe, fc) = (frames(est), frames(clean));
    let mask = voiced(&fc);
    Score {
        si_sdr: Some(si_sdr(est, clean)),
        leak_db: Some(leak_db(mix, est, clean)),
        flatness: flatness(&fe, &mask),
        hf_db: hf_db(&fe, &fc, &mask),
        ..Score::default()
    }
}

/// A recording's numbers without a reference: the self-leak, the voice's level against the mix
/// (dB), flatness and the 3-8 kHz share against the mix's, on the frames `mask` keeps.
pub fn clip_score(mix: &[f64], est: &[f64], mask: &[bool]) -> (Score, f64) {
    let (fe, fm) = (frames(est), frames(mix));
    let (re, rm) = (rms(est), rms(mix));
    let level = if re > 0.0 && rm > 0.0 { 20.0 * (re / rm).log10() } else { FLOOR_DB };
    (Score { leak_db: Some(self_leak_db(mix, est)), flatness: flatness(&fe, mask), hf_db: hf_db(&fe, &fm, mask), ..Score::default() }, level)
}

// ---------------------------------------------------------------- the material

/// One mix: the clean voice and what it is under.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    /// `music`, `noise` or `sung`.
    pub kind: &'static str,
    pub bed: String,
    pub snr_db: f64,
    pub clean: Vec<f64>,
    pub mix: Vec<f64>,
}

/// `clean` over `bed` at `snr_db`, both scaled so the mix peaks at most at −1 dBFS.
pub fn material(name: String, kind: &'static str, bed: &str, snr_db: f64, clean: &[f64], interferer: &[f64], seed: u64) -> Material {
    let mix = make_mix(clean, interferer, snr_db, seed);
    let peak = mix.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let g = if peak > 0.891 { 0.891 / peak } else { 1.0 };
    Material { name, kind, bed: bed.to_string(), snr_db, clean: clean.iter().map(|v| v * g).collect(), mix: mix.iter().map(|v| v * g).collect() }
}

/// `w` as mono at [`RATE`] (the channels' mean; resampled when it has another rate), at most
/// `seconds` long.
fn mono_48k(w: &Wav, seconds: f64) -> Vec<f64> {
    let m: Vec<f32> = w.mono().iter().map(|v| *v as f32).collect();
    let len = (m.len() as f64 * f64::from(RATE) / f64::from(w.rate.max(1))).round() as usize;
    let y = effectcraft_aibridge::enhance::resample(&m, w.rate, RATE, len);
    let cap = (seconds * f64::from(RATE)) as usize;
    y.iter().take(cap).map(|v| f64::from(*v)).collect()
}

/// Every material: the takes over the music beds and in the noises, the sung line over the music
/// beds (see the module docs).
pub fn materials(takes: &[(String, Vec<f64>)], music: &[(String, Vec<f64>)], sung: &[f64]) -> Vec<Material> {
    let mut out = vec![];
    let longest = takes.iter().map(|t| t.1.len()).chain([sung.len()]).max().unwrap_or(0);
    let mut beds: Vec<(String, Vec<f64>)> = vec![("chord".into(), chord_bed(longest))];
    beds.extend(music.iter().cloned());
    let voices: Vec<Vec<f64>> = takes.iter().map(|t| t.1.clone()).collect();
    for (ti, (take, clean)) in takes.iter().enumerate() {
        for (bi, (bed, x)) in beds.iter().enumerate() {
            for (si, snr) in MUSIC_SNRS.iter().enumerate() {
                let seed = ((ti as u64) << 32) | ((bi as u64) << 16) | si as u64;
                out.push(material(format!("{take}-{bed}-{snr:.0}db"), "music", bed, *snr, clean, x, seed));
            }
        }
        let noises: [(&str, Vec<f64>); 3] = [
            ("pink", pink(clean.len(), 0x2324 + ti as u64)),
            ("babble", babble(&voices, ti, clean.len(), 0x2325 + ti as u64)),
            ("room", room_tone(clean.len(), 0x2326 + ti as u64)),
        ];
        for (ni, (bed, x)) in noises.iter().enumerate() {
            for (si, snr) in NOISE_SNRS.iter().enumerate() {
                let seed = ((ti as u64) << 32) | (((ni + 100) as u64) << 16) | si as u64;
                out.push(material(format!("{take}-{bed}-{snr:.0}db"), "noise", bed, *snr, clean, x, seed));
            }
        }
    }
    for (bi, (bed, x)) in beds.iter().enumerate() {
        for (si, snr) in MUSIC_SNRS.iter().enumerate() {
            out.push(material(format!("sung-{bed}-{snr:.0}db"), "sung", bed, *snr, sung, x, (0xFFu64 << 32) | ((bi as u64) << 16) | si as u64));
        }
    }
    out
}

// ---------------------------------------------------------------- the worker

fn as_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|v| *v as f32).collect()
}

/// A float32 WAV's samples as mono f64 at [`RATE`], `n` long (the enhancer writes 48 kHz mono).
fn read_mono(path: &Path, n: usize) -> Result<Vec<f64>, String> {
    let (rate, ch, y) = effectcraft_aibridge::separate::read_wav(path)?;
    if rate != RATE {
        return Err(format!("{}: {rate} Hz, not {RATE}", path.display()));
    }
    let ch = usize::from(ch.max(1));
    let mut m: Vec<f64> = y.chunks(ch).map(|f| f.iter().map(|v| f64::from(*v)).sum::<f64>() / ch as f64).collect();
    m.resize(n, 0.0);
    Ok(m)
}

/// The worker's `separate` on the file `input` into `output`.
fn separate(host: &MlHost, input: &Path, output: &Path, model: &str, mode: Option<&str>, n: usize) -> Result<Vec<f64>, String> {
    let p = SeparateParams {
        input: input.display().to_string(),
        output: output.display().to_string(),
        model: model.into(),
        mode: mode.map(str::to_string),
        atten_limit_db: None,
    };
    host.separate(&p, &Sched::user("Voice separation bench"), &mut |_| true)?;
    read_mono(output, n)
}

/// The worker's `enhance` (ClearVoice, denoise only) on the file `input` into `output`.
fn clearvoice(host: &MlHost, input: &Path, output: &Path, n: usize) -> Result<Vec<f64>, String> {
    let p = EnhanceParams {
        input: input.display().to_string(),
        output: output.display().to_string(),
        engine: Some("clearvoice".into()),
        denoise: Some(true),
        restore: Some(false),
        chunks: None,
        chunk: None,
    };
    host.enhance(&p, &Sched::user("Voice separation bench"), &mut |_| true)?;
    read_mono(output, n)
}

/// Each path's voice for the mix in `dir` (`input.wav` written first), in [`PATHS`] order, with
/// the seconds each took; `only` limits the paths run (the rest read `None`). `music_cv` runs on
/// this call's `music` stem only (`--only music_cv` runs `music` too, and a stem
/// left in `dir` by an earlier run, of another mix or length, is never read).
fn run_paths(host: &MlHost, dir: &Path, mix: &[f64], only: &[String]) -> Result<Vec<Option<(Result<Vec<f64>, String>, f64)>>, String> {
    let n = mix.len();
    let input = dir.join("input.wav");
    write_wav(&input, &Wav { rate: RATE, channels: 1, samples: as_f32(mix) })?;
    let mut out: Vec<Option<(Result<Vec<f64>, String>, f64)>> = vec![];
    let wanted = |p: &str| only.is_empty() || only.iter().any(|o| o == p || (p == "music" && o == "music_cv"));
    let mut stem_ok = false;
    for p in PATHS {
        if p != "input" && !wanted(p) {
            out.push(None);
            continue;
        }
        let path = dir.join(format!("{p}.wav"));
        let t = Instant::now();
        let r = match p {
            "input" => Ok(mix.to_vec()),
            "fast" => separate(host, &input, &path, "dfn3", Some("fast"), n),
            // No mode: the network alone (`music` on workers now, the same run).
            "music" => separate(host, &input, &path, "htdemucs", None, n),
            "best" => separate(host, &input, &path, "htdemucs", Some("best"), n),
            "clearvoice" => clearvoice(host, &input, &path, n),
            _ => {
                let stem = dir.join("music.wav");
                if stem_ok { clearvoice(host, &stem, &path, n) } else { Err("needs the music path, which failed on this mix".into()) }
            }
        };
        if p == "music" {
            stem_ok = r.is_ok();
        }
        out.push(Some((r, t.elapsed().as_secs_f64())));
    }
    Ok(out)
}

// ---------------------------------------------------------------- the report

fn cell(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "n/a".to_string(), |v| format!("{v:.digits$}"))
}

/// The mean of the `Some` values.
fn mean(v: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let v: Vec<f64> = v.flatten().filter(|x| x.is_finite()).collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

/// The summary of `rows` (material, scores by [`PATHS`]) whose material `pick` keeps: per path,
/// the mean SI-SDR, its gain over the mix, the leak, the flatness and the 3-8 kHz share.
pub fn summary(title: &str, rows: &[(Material, Vec<Score>)], pick: &dyn Fn(&Material) -> bool) -> String {
    let rs: Vec<&(Material, Vec<Score>)> = rows.iter().filter(|r| pick(&r.0)).collect();
    let mut s = format!("**{title}** ({} mixes)\n\n| path | SI-SDR dB | gain dB | leak dB | flatness | 3-8 kHz dB |\n|---|---|---|---|---|---|\n", rs.len());
    let input = mean(rs.iter().map(|r| r.1.first().and_then(|s| s.si_sdr)));
    for (i, p) in PATHS.iter().enumerate() {
        let col = |f: &dyn Fn(&Score) -> Option<f64>| mean(rs.iter().map(|r| r.1.get(i).and_then(f)));
        let sdr = col(&|s| s.si_sdr);
        let gain = if i == 0 { None } else { sdr.zip(input).map(|(a, b)| a - b) };
        let leak = if i == 0 { None } else { col(&|s| s.leak_db) };
        s.push_str(&format!(
            "| {p} | {} | {} | {} | {} | {} |\n",
            cell(sdr, 2),
            cell(gain, 2),
            cell(leak, 1),
            cell(col(&|s| s.flatness), 3),
            cell(col(&|s| s.hf_db), 2)
        ));
    }
    s
}

fn tsv_row(m: &Material, scores: &[Score]) -> String {
    let mut c = vec![m.name.clone(), m.kind.to_string(), m.bed.clone(), format!("{:.0}", m.snr_db)];
    for s in scores {
        c.extend([cell(s.si_sdr, 2), cell(s.leak_db, 1), cell(s.flatness, 3), cell(s.hf_db, 2), cell(s.seconds, 1)]);
    }
    c.join("\t")
}

fn tsv_header() -> String {
    let mut h = vec!["mix".to_string(), "kind".into(), "bed".into(), "snr_db".into()];
    for p in PATHS {
        h.extend(["si_sdr", "leak_db", "flatness", "hf_db", "seconds"].iter().map(|k| format!("{p}_{k}")));
    }
    h.join("\t")
}

/// The clip's audio (a WAV, or a movie's first audio track through the media reader) as mono at
/// [`RATE`], `seconds` from `start`.
fn clip_audio(path: &Path, start: f64, seconds: f64) -> Result<Vec<f64>, String> {
    let is_wav = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("wav"));
    if is_wav {
        let w = read_wav(path)?;
        let all = mono_48k(&w, f64::MAX);
        let a = (start.max(0.0) * f64::from(RATE)) as usize;
        return Ok(all.iter().skip(a).take((seconds * f64::from(RATE)) as usize).copied().collect());
    }
    let footage = effectcraft_media::probe(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pool = effectcraft_media::MediaPool::new();
    let t = effectcraft_engine::time::Tick::from_seconds_f64(start.max(0.0));
    let (rate, stereo) = pool.audio_native(&footage, 0, t, seconds)?.ok_or_else(|| format!("{}: no audio", path.display()))?;
    let w = Wav { rate, channels: 2, samples: stereo };
    Ok(mono_48k(&w, seconds))
}

fn bench_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let usage = |what: &str| Failure::Usage(format!("audio-isolate bench needs {what}\n{USAGE}"));
    let clean_dir = args.opt("--clean").ok_or_else(|| usage("--clean"))?;
    let out_dir = PathBuf::from(args.opt("--out").ok_or_else(|| usage("--out"))?);
    let seconds = args.num("--seconds")?.unwrap_or(TAKE_SECONDS).clamp(1.0, 600.0);
    let only: Vec<String> = args.opt("--only").map(|o| o.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).unwrap_or_default();
    let wavs = |d: &str| -> Result<Vec<(String, Vec<f64>)>, String> {
        let mut v = vec![];
        let mut files: Vec<PathBuf> = std::fs::read_dir(d)
            .map_err(|e| format!("{d}: {e}"))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wav")))
            .collect();
        files.sort();
        for f in files {
            let name = f.file_stem().map_or_else(|| "take".to_string(), |s| s.to_string_lossy().into_owned());
            v.push((name, mono_48k(&read_wav(&f)?, seconds)));
        }
        if v.is_empty() {
            return Err(format!("{d}: no WAV files"));
        }
        Ok(v)
    };
    let takes = wavs(clean_dir)?;
    let music = match args.opt("--music") {
        Some(d) => wavs(d)?,
        None => vec![],
    };
    let sung = sung_line(12.0 * 0.8 + 0.8, 0x50_4e47);
    let mats = materials(&takes, &music, &sung);
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let host = MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    let result = run_bench(&host, &mats, &out_dir, &only, args, json_out);
    host.stop();
    result
}

fn run_bench(host: &MlHost, mats: &[Material], out_dir: &Path, only: &[String], args: &Args, json_out: bool) -> Result<(), Failure> {
    let mut rows: Vec<(Material, Vec<Score>)> = vec![];
    let mut table = tsv_header();
    let mut errors = vec![];
    for (i, m) in mats.iter().enumerate() {
        let dir = out_dir.join(&m.name);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        write_wav(&dir.join("clean.wav"), &Wav { rate: RATE, channels: 1, samples: as_f32(&m.clean) })?;
        let mut scores = vec![];
        for (p, r) in PATHS.iter().zip(run_paths(host, &dir, &m.mix, only)?) {
            scores.push(match r {
                None => Score::default(),
                Some((Ok(est), secs)) => Score { seconds: (*p != "input").then_some(secs), ..score(&m.mix, &est, &m.clean) },
                Some((Err(e), _)) => {
                    errors.push(format!("{} {p}: {e}", m.name));
                    Score { error: Some(e), ..Score::default() }
                }
            });
        }
        table.push('\n');
        table.push_str(&tsv_row(m, &scores));
        note!("audio-isolate bench: {} ({}/{})", m.name, i + 1, mats.len());
        rows.push((m.clone(), scores));
    }
    table.push('\n');
    std::fs::write(out_dir.join("results.tsv"), &table).map_err(|e| format!("results.tsv: {e}"))?;
    let mut md = String::new();
    md.push_str(&summary("Speech over music (all beds)", &rows, &|m| m.kind == "music"));
    for bed in rows.iter().filter(|r| r.0.kind == "music").map(|r| r.0.bed.clone()).collect::<std::collections::BTreeSet<_>>() {
        md.push('\n');
        md.push_str(&summary(&format!("Speech over {bed}"), &rows, &|m| m.kind == "music" && m.bed == bed));
    }
    md.push('\n');
    md.push_str(&summary("Dialogue in noise (all noises)", &rows, &|m| m.kind == "noise"));
    for bed in ["pink", "babble", "room"] {
        md.push('\n');
        md.push_str(&summary(&format!("Dialogue in {bed}"), &rows, &|m| m.kind == "noise" && m.bed == bed));
    }
    md.push('\n');
    md.push_str(&summary("Sung line over music", &rows, &|m| m.kind == "sung"));
    // The clean voices' own flatness, for scale.
    let clean_flat = mean(rows.iter().map(|r| {
        let f = frames(&r.0.clean);
        flatness(&f, &voiced(&f))
    }));
    md.push_str(&format!("\nThe clean voices' flatness: {}\n", cell(clean_flat, 3)));
    if let Some(clip) = args.opt("--clip") {
        md.push('\n');
        md.push_str(&clip_report(host, Path::new(clip), out_dir, only, args)?);
    }
    std::fs::write(out_dir.join("summary.md"), &md).map_err(|e| format!("summary.md: {e}"))?;
    if json_out {
        say!("{}", json!({"table": out_dir.join("results.tsv").display().to_string(), "summary": md, "errors": errors}));
    } else {
        say!("{md}");
        for e in &errors {
            say!("error: {e}");
        }
    }
    Ok(())
}

/// The clip's section of the report: per path, the reference-free numbers ([`clip_score`]) on the
/// frames Best's voice is voiced in (the mix's when Best didn't run).
fn clip_report(host: &MlHost, clip: &Path, out_dir: &Path, only: &[String], args: &Args) -> Result<String, Failure> {
    let start = args.num("--clip-start")?.unwrap_or(0.0);
    let secs = args.num("--clip-seconds")?.unwrap_or(120.0).clamp(1.0, 1_800.0);
    let mix = clip_audio(clip, start, secs)?;
    let dir = out_dir.join("clip");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let outs = run_paths(host, &dir, &mix, only)?;
    let best = PATHS.iter().position(|p| *p == "best").and_then(|i| outs.get(i)).and_then(|o| o.as_ref()).and_then(|o| o.0.as_ref().ok());
    let mask = voiced(&frames(best.map_or(&mix, |v| v)));
    let mut s = format!(
        "**The user's clip** ({}, {start:.0}-{:.0} s; no reference: the leak is Background's projection on the path's own voice)\n\n| path | voice level dB | self-leak dB | flatness | 3-8 kHz vs mix dB | seconds |\n|---|---|---|---|---|---|\n",
        clip.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
        start + mix.len() as f64 / f64::from(RATE)
    );
    for (p, o) in PATHS.iter().zip(outs) {
        let row = match o {
            Some((Ok(est), t)) if *p != "input" => {
                let (sc, level) = clip_score(&mix, &est, &mask);
                format!("| {p} | {:.1} | {} | {} | {} | {t:.1} |\n", level, cell(sc.leak_db, 1), cell(sc.flatness, 3), cell(sc.hf_db, 2))
            }
            Some((Ok(_), _)) => {
                let f = frames(&mix);
                format!("| {p} | 0.0 | n/a | {} | 0.00 | n/a |\n", cell(flatness(&f, &mask), 3))
            }
            Some((Err(e), _)) => format!("| {p} | error: {e} | | | | |\n"),
            None => format!("| {p} | not run | | | | |\n"),
        };
        s.push_str(&row);
    }
    Ok(s)
}

/// `audio-isolate bench …` (see the module docs).
pub fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    bench_cmd(args, json_out)
}

#[cfg(test)]
#[path = "audio_isolate_bench_tests.rs"]
mod tests;

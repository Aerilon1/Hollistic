//! `effectcraft-cli audio-isolate`:
//! Voice Isolation's render path headless, and its evaluation. See `docs/voice-isolation-eval.md`.
//!
//! - `audio-isolate <in.wav> <out.wav> [--mode fast|best|music] [--amount 0-100]
//!   [--output voice|background|both] [--dereverb 0-100]`: the effect over a WAV file, through
//!   the ML worker `ai-check` finds (next to the CLI, or `EFFECTCRAFT_ML_WORKER`). The render
//!   runs on the processed-audio cache's grid (30 s chunks with the effect's context each side),
//!   then the live mix. The output is a float32 WAV at the input's rate and channel count.
//! - `audio-isolate eval --clean <dir> [--noise <dir>] [--music <dir>] --out <dir>`: mixes of
//!   the clean takes with the noise / music files at 0, 5 and 10 dB SNR (seeded), each run as the
//!   input, Fast and Best; a table of SI-SDR, its improvement, the ECAPA voice similarity to the
//!   clean take and seconds per minute of audio, A/B WAV files per mix and the acceptance per mix
//!   type ([`acceptance`]). Never downloads a model or a dataset.
//! - `--restore`: Voice Isolation's Restore (Sidon, in the ML worker;
//!   never downloads its weights); in `eval` the `sidon` (the mix through Sidon alone) and
//!   `best_restore` columns, so "Best beats the Sidon-only path" and Restore's voice drift are measured.

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use effectcraft_aibridge::separate::WorkerSeparator;
use effectcraft_aibridge::worker::MlHost;
use effectcraft_effects::Params;
use effectcraft_effects::audio_rack::cached::{AudioJob, CachedAudio, RestoreReq, Restorer, SeparateReq, Separator};
use effectcraft_effects::audio_rack::{RackEffect, Step};
use effectcraft_effects::audio_voice::{MODES, OUTPUTS, VOICE_ISOLATION};
use effectcraft_engine::project::Value;
use serde_json::json;

use super::{Args, Failure, write_line};

pub const USAGE: &str =
    "usage: effectcraft-cli audio-isolate <in.wav> <out.wav> [--mode fast|best|music] [--amount 0-100] [--output voice|background|both] [--dereverb 0-100] [--restore]
       effectcraft-cli audio-isolate eval --clean DIR [--noise DIR] [--music DIR] --out DIR [--restore]";

/// Seconds per render chunk (the processed-audio cache's).
pub const CHUNK_SECONDS: u32 = 30;
/// The SNRs (dB) `eval` mixes at.
pub const SNRS: [f64; 3] = [0.0, 5.0, 10.0];
/// SI-SDR of a perfect estimate (dB): reported as this cap.
pub const SI_SDR_CAP: f64 = 100.0;

/// What `audio-isolate` runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opts {
    /// Index into [`MODES`].
    pub mode: u32,
    pub amount: f64,
    /// Index into [`OUTPUTS`].
    pub output: u32,
    pub dereverb: f64,
    /// Restore (Sidon after separation).
    pub restore: bool,
}

impl Default for Opts {
    fn default() -> Opts {
        Opts { mode: 0, amount: 100.0, output: 0, dereverb: 0.0, restore: false }
    }
}

fn pick(list: &[&str], v: &str, what: &str) -> Result<u32, String> {
    list.iter().position(|x| x.eq_ignore_ascii_case(v)).map(|i| i as u32).ok_or_else(|| {
        let names: Vec<String> = list.iter().map(|s| s.to_ascii_lowercase()).collect();
        format!("{what} `{v}`: {}", names.join(", "))
    })
}

fn percent(args: &Args, k: &str, default: f64) -> Result<f64, String> {
    let v = args.num(k)?.unwrap_or(default);
    if !(0.0..=100.0).contains(&v) {
        return Err(format!("{k}: 0 to 100 (not {v})"));
    }
    Ok(v)
}

/// The options on the command line.
pub fn parse_opts(args: &Args) -> Result<Opts, String> {
    Ok(Opts {
        mode: args.opt("--mode").map_or(Ok(0), |m| pick(&MODES, m, "--mode"))?,
        amount: percent(args, "--amount", 100.0)?,
        output: args.opt("--output").map_or(Ok(0), |o| pick(&OUTPUTS, o, "--output"))?,
        dereverb: percent(args, "--dereverb", 0.0)?,
        restore: args.flag("--restore"),
    })
}

// ---------------------------------------------------------------- WAV files

/// Interleaved audio.
#[derive(Clone, Debug, PartialEq)]
pub struct Wav {
    pub rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl Wav {
    pub fn frames(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }
    /// Mono (the channels' mean), as f64.
    pub fn mono(&self) -> Vec<f64> {
        let ch = usize::from(self.channels.max(1));
        self.samples.chunks(ch).map(|f| f.iter().map(|v| f64::from(*v)).sum::<f64>() / ch as f64).collect()
    }
}

/// A PCM (16 / 24 / 32-bit) or float (32 / 64-bit) WAV file.
pub fn read_wav(path: &Path) -> Result<Wav, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = |why: &str| format!("{}: {why}", path.display());
    if b.get(0..4) != Some(b"RIFF") || b.get(8..12) != Some(b"WAVE") {
        return Err(bad("not a WAV file"));
    }
    let u16_at = |i: usize| b.get(i..i + 2).and_then(|s| s.try_into().ok()).map(u16::from_le_bytes);
    let u32_at = |i: usize| b.get(i..i + 4).and_then(|s| s.try_into().ok()).map(u32::from_le_bytes);
    let (mut fmt, mut i) = (None, 12usize);
    while let (Some(id), Some(len)) = (b.get(i..i + 4), u32_at(i + 4)) {
        let (start, len) = (i + 8, usize::try_from(len).unwrap_or(usize::MAX));
        let end = start.saturating_add(len).min(b.len());
        match id {
            b"fmt " => {
                let tag = u16_at(start).ok_or_else(|| bad("short fmt chunk"))?;
                // WAVE_FORMAT_EXTENSIBLE: the subformat's first two bytes are the tag.
                let tag = if tag == 0xFFFE { u16_at(start + 24).ok_or_else(|| bad("short fmt chunk"))? } else { tag };
                let channels = u16_at(start + 2).ok_or_else(|| bad("short fmt chunk"))?;
                let rate = u32_at(start + 4).ok_or_else(|| bad("short fmt chunk"))?;
                let bits = u16_at(start + 14).ok_or_else(|| bad("short fmt chunk"))?;
                fmt = Some((tag, channels, rate, bits));
            }
            b"data" => {
                let (tag, channels, rate, bits) = fmt.ok_or_else(|| bad("data before fmt"))?;
                if channels == 0 || rate == 0 {
                    return Err(bad("no channels or no rate"));
                }
                let data = b.get(start..end).ok_or_else(|| bad("short data chunk"))?;
                let samples: Vec<f32> = match (tag, bits) {
                    (1, 16) => data.as_chunks::<2>().0.iter().map(|c| f32::from(i16::from_le_bytes(*c)) / 32_768.0).collect(),
                    (1, 24) => data.as_chunks::<3>().0.iter().map(|c| (i32::from_le_bytes([0, c[0], c[1], c[2]]) >> 8) as f32 / 8_388_608.0).collect(),
                    (1, 32) => data.as_chunks::<4>().0.iter().map(|c| (f64::from(i32::from_le_bytes(*c)) / 2_147_483_648.0) as f32).collect(),
                    (3, 32) => data.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
                    (3, 64) => data.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
                    _ => return Err(bad(&format!("unsupported WAV format (tag {tag}, {bits} bits)"))),
                };
                let ch = usize::from(channels);
                let n = samples.len() / ch * ch;
                let mut samples = samples;
                samples.truncate(n);
                return Ok(Wav { rate, channels, samples });
            }
            _ => {}
        }
        i = start.saturating_add(len).saturating_add(len & 1);
    }
    Err(bad("no data chunk"))
}

/// `w` as a float32 WAV file.
pub fn write_wav(path: &Path, w: &Wav) -> Result<(), String> {
    effectcraft_aibridge::separate::write_wav(path, &w.samples, w.rate, w.channels)
}

fn to_stereo(w: &Wav) -> Result<Vec<f32>, String> {
    match w.channels {
        1 => Ok(w.samples.iter().flat_map(|v| [*v, *v]).collect()),
        2 => Ok(w.samples.clone()),
        n => Err(format!("{n} channels: Voice Isolation takes mono or stereo WAV files")),
    }
}

// ---------------------------------------------------------------- the render path

/// The render job: separation through `sep` (none: an error naming the missing worker).
struct Job<'a> {
    sep: Option<&'a dyn Separator>,
    /// Restore's restorer (none: an error).
    rest: Option<&'a dyn Restorer>,
}

impl AudioJob for Job<'_> {
    fn progress(&self, _: f32) {}
    fn cancelled(&self) -> bool {
        false
    }
    fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
        match self.sep {
            Some(s) => s.separate(req, &|| false),
            None => Err("no AI worker in this session".into()),
        }
    }
    fn restore(&self, req: &RestoreReq) -> Result<Vec<f32>, String> {
        match self.rest {
            Some(r) => r.restore(req, &|| false),
            None => Err("Restore needs --restore and the AI runtime".into()),
        }
    }
}

/// Voice Isolation's parameters for `o` (the rest at their defaults).
pub fn steps(o: &Opts) -> Vec<Step> {
    let mut p = Params::default();
    for s in VOICE_ISOLATION.spec().params {
        p.values.insert(s.id.into(), s.default);
    }
    p.values.insert("mode".into(), Value::Enum(o.mode));
    p.values.insert("amount".into(), Value::Scalar(o.amount));
    p.values.insert("output".into(), Value::Enum(o.output));
    p.values.insert("dereverb".into(), Value::Scalar(o.dereverb));
    p.values.insert("restore".into(), Value::Enum(u32::from(o.restore)));
    vec![Step { at: 0, params: p }]
}

/// `c`'s render of interleaved stereo `input` at `rate` on the processed-audio cache's grid:
/// chunks of [`CHUNK_SECONDS`], each rendered with the effect's context on both sides (silence
/// past the ends) and cropped. `c.channels(p)` samples per frame.
pub fn render_chunks(c: &dyn CachedAudio, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String> {
    let frames = input.len() / 2;
    let chunk = usize::try_from(CHUNK_SECONDS.saturating_mul(rate.max(1))).unwrap_or(usize::MAX).max(1);
    let p = steps.first().map(|s| s.params.clone()).unwrap_or_default();
    let chans = c.channels(&p).max(2);
    let ctx_s = c.context(&p, rate);
    let ctx = if ctx_s.is_finite() { (ctx_s.clamp(0.0, 60.0) * f64::from(rate)).ceil() as usize } else { 0 };
    let mut out = Vec::with_capacity(frames * chans);
    let mut k = 0usize;
    while k * chunk < frames {
        let (a, b) = (k * chunk, ((k + 1) * chunk).min(frames));
        // [a − ctx, b + ctx), silence outside the input.
        let n = b - a + 2 * ctx;
        let mut x = vec![0.0f32; n * 2];
        for (j, fr) in x.chunks_mut(2).enumerate() {
            let Some(src) = (a + j).checked_sub(ctx).filter(|s| *s < frames) else { continue };
            if let Some(s) = input.get(src * 2..src * 2 + 2) {
                fr.copy_from_slice(s);
            }
        }
        let y = c.render(job, &x, rate, steps)?;
        if y.len() != n * chans {
            return Err(format!("the render returned {} samples for {}", y.len(), n * chans));
        }
        out.extend_from_slice(y.get(ctx * chans..(ctx + b - a) * chans).ok_or("the render's crop is out of range")?);
        note!("audio-isolate: {:.0}/{:.0} s", b as f64 / f64::from(rate.max(1)), frames as f64 / f64::from(rate.max(1)));
        k += 1;
    }
    Ok(out)
}

/// `input` through Voice Isolation with `o` (separation by `sep`). Amount 0 on Voice or
/// Background is the input exactly, with no separation.
pub fn isolate(input: &Wav, o: &Opts, sep: Option<&dyn Separator>) -> Result<Wav, String> {
    isolate_with(input, o, sep, None)
}

/// [`isolate`] with Restore's restorer.
pub fn isolate_with(input: &Wav, o: &Opts, sep: Option<&dyn Separator>, rest: Option<&dyn Restorer>) -> Result<Wav, String> {
    if o.amount == 0.0 && o.output != 2 {
        return Ok(input.clone());
    }
    let stereo = to_stereo(input)?;
    let st = steps(o);
    let wet = render_chunks(&VOICE_ISOLATION, &Job { sep, rest }, &stereo, input.rate, &st)?;
    let mut out = vec![0.0f32; stereo.len()];
    VOICE_ISOLATION.mix(&stereo, &wet, &st, &mut out);
    let samples = if input.channels == 1 { out.chunks(2).map(|f| f.first().copied().unwrap_or(0.0)).collect() } else { out };
    Ok(Wav { rate: input.rate, channels: input.channels, samples })
}

/// The ML worker `ai-check` finds, and a separator over it.
fn worker() -> (Arc<MlHost>, WorkerSeparator) {
    let host = MlHost::ensure_installed(effectcraft_host::config_dir().as_deref());
    (host.clone(), WorkerSeparator::with_host(host))
}

fn isolate_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let (Some(input), Some(output)) = (args.pos.first(), args.pos.get(1)) else { return Err(Failure::Usage(USAGE.into())) };
    let o = parse_opts(args).map_err(Failure::Usage)?;
    let w = read_wav(Path::new(input))?;
    let t = Instant::now();
    // Amount 0 on Voice / Background needs no worker.
    let out = if o.amount == 0.0 && o.output != 2 {
        isolate(&w, &o, None)?
    } else {
        let (host, sep) = worker();
        // `--restore`: Sidon in the ML worker (never downloads).
        let rest = effectcraft_aibridge::enhance::SidonRestorer::with_host(host.clone());
        let r = isolate_with(&w, &o, Some(&sep), o.restore.then_some(&rest as &dyn Restorer));
        host.stop();
        r?
    };
    write_wav(Path::new(output), &out)?;
    let seconds = w.frames() as f64 / f64::from(w.rate.max(1));
    let v = json!({"input": input, "output": output, "seconds": seconds, "rate": out.rate, "channels": out.channels,
        "mode": MODES.get(o.mode as usize), "elapsed": t.elapsed().as_secs_f64()});
    if json_out {
        say!("{v}");
    } else {
        say!("{output}: {seconds:.1} s at {} Hz in {:.1} s", out.rate, t.elapsed().as_secs_f64());
    }
    Ok(())
}

// ---------------------------------------------------------------- evaluation

/// The scale-invariant signal-to-distortion ratio (dB) of `est` against `reference` (both made
/// zero-mean; the shorter length), capped at ±[`SI_SDR_CAP`].
pub fn si_sdr(est: &[f64], reference: &[f64]) -> f64 {
    let n = est.len().min(reference.len());
    if n == 0 {
        return -SI_SDR_CAP;
    }
    let (me, mr) = (est[..n].iter().sum::<f64>() / n as f64, reference[..n].iter().sum::<f64>() / n as f64);
    let (mut er, mut rr) = (0.0f64, 0.0f64);
    for (e, r) in est[..n].iter().zip(&reference[..n]) {
        er += (e - me) * (r - mr);
        rr += (r - mr) * (r - mr);
    }
    if rr <= 0.0 {
        return -SI_SDR_CAP;
    }
    let alpha = er / rr;
    let (mut tt, mut ee) = (0.0f64, 0.0f64);
    for (e, r) in est[..n].iter().zip(&reference[..n]) {
        let t = alpha * (r - mr);
        tt += t * t;
        ee += (e - me - t).powi(2);
    }
    if ee <= tt * 1e-10 {
        return SI_SDR_CAP;
    }
    if tt <= 0.0 {
        return -SI_SDR_CAP;
    }
    (10.0 * (tt / ee).log10()).clamp(-SI_SDR_CAP, SI_SDR_CAP)
}

fn rms(x: &[f64]) -> f64 {
    if x.is_empty() { 0.0 } else { (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt() }
}

/// A seeded 64-bit mix (splitmix64).
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// `x` at `from` Hz resampled to `to` Hz (linear: interferers for the evaluation's mixes only).
pub fn resample_linear(x: &[f64], from: u32, to: u32) -> Vec<f64> {
    if from == to || x.is_empty() || from == 0 || to == 0 {
        return x.to_vec();
    }
    let n = (x.len() as f64 * f64::from(to) / f64::from(from)).round() as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 * f64::from(from) / f64::from(to);
            let j = t.floor() as usize;
            let f = t - j as f64;
            let a = x.get(j).copied().unwrap_or(0.0);
            let b = x.get(j + 1).copied().unwrap_or(a);
            a + f * (b - a)
        })
        .collect()
}

/// `clean` plus `interferer` (looped from a seeded offset) scaled to `snr_db` below it.
pub fn make_mix(clean: &[f64], interferer: &[f64], snr_db: f64, seed: u64) -> Vec<f64> {
    if interferer.is_empty() {
        return clean.to_vec();
    }
    let off = usize::try_from(mix64(seed) % interferer.len() as u64).unwrap_or(0);
    let n: Vec<f64> = (0..clean.len()).map(|i| interferer.get((off + i) % interferer.len()).copied().unwrap_or(0.0)).collect();
    let (rc, rn) = (rms(clean), rms(&n));
    let g = if rn > 0.0 { rc / rn / 10f64.powf(snr_db / 20.0) } else { 0.0 };
    clean.iter().zip(&n).map(|(c, v)| c + g * v).collect()
}

/// The methods `eval` runs on each mix, in table order (`input` is the mix itself).
/// `sidon` (the mix through Sidon, no isolation: Speech Studio's enhancement path) and
/// `best_restore` (Best with Restore) run with `--restore`; without it their columns read `n/a`.
pub const METHODS: [&str; 5] = ["input", "fast", "best", "sidon", "best_restore"];

/// The table's columns: per mix, then per method its SI-SDR, SI-SDR improvement (not for the
/// input), ECAPA similarity to the clean take and seconds per minute of audio (not for the input).
pub fn header() -> Vec<String> {
    let mut h: Vec<String> = ["mix", "type", "snr_db"].iter().map(|s| (*s).to_string()).collect();
    for m in METHODS {
        h.push(format!("{m}_si_sdr"));
        if m != "input" {
            h.push(format!("{m}_si_sdri"));
        }
        h.push(format!("{m}_ecapa"));
        if m != "input" {
            h.push(format!("{m}_s_per_min"));
        }
    }
    h
}

/// One method's result on one mix.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Score {
    pub si_sdr: Option<f64>,
    pub ecapa: Option<f64>,
    pub s_per_min: Option<f64>,
    pub error: Option<String>,
}

/// One mix's row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    pub mix: String,
    pub kind: String,
    pub snr_db: f64,
    /// By [`METHODS`] order.
    pub scores: Vec<Score>,
}

fn cell(v: Option<f64>, digits: usize) -> String {
    v.map_or_else(|| "n/a".to_string(), |v| format!("{v:.digits$}"))
}

/// A row's cells in [`header`] order.
pub fn cells(r: &Row) -> Vec<String> {
    let mut c = vec![r.mix.clone(), r.kind.clone(), format!("{:.0}", r.snr_db)];
    let input = r.scores.first().and_then(|s| s.si_sdr);
    for (i, m) in METHODS.iter().enumerate() {
        let s = r.scores.get(i).cloned().unwrap_or_default();
        c.push(cell(s.si_sdr, 2));
        if *m != "input" {
            c.push(cell(s.si_sdr.zip(input).map(|(a, b)| a - b), 2));
        }
        c.push(cell(s.ecapa, 3));
        if *m != "input" {
            c.push(cell(s.s_per_min, 1));
        }
    }
    c
}

/// The acceptance per mix type: Best beats Fast by at least 3 dB SI-SDR on music under dialogue
/// (the mean over its mixes), and every result's ECAPA similarity is at least the input mix's.
pub fn acceptance(rows: &[Row]) -> Vec<String> {
    let idx = |m: &str| METHODS.iter().position(|x| *x == m);
    let (Some(fast), Some(best)) = (idx("fast"), idx("best")) else { return vec![] };
    // Each type once, in first-seen order (rows go take by take, so a
    // plain `dedup` listed every type once per clean take).
    let mut kinds: Vec<&str> = vec![];
    for r in rows {
        if !kinds.contains(&r.kind.as_str()) {
            kinds.push(r.kind.as_str());
        }
    }
    let mut out = vec![];
    for kind in kinds {
        let rs: Vec<&Row> = rows.iter().filter(|r| r.kind == kind).collect();
        let gaps: Vec<f64> = rs.iter().filter_map(|r| r.scores.get(best)?.si_sdr.zip(r.scores.get(fast)?.si_sdr).map(|(b, f)| b - f)).collect();
        // The plan's "Best clearly beats the speech-enhancer-only path".
        if let Some(sidon) = idx("sidon") {
            let over: Vec<f64> = rs.iter().filter_map(|r| r.scores.get(best)?.si_sdr.zip(r.scores.get(sidon)?.si_sdr).map(|(b, s)| b - s)).collect();
            if !over.is_empty() {
                let mean = over.iter().sum::<f64>() / over.len() as f64;
                out.push(format!("{kind}: Best beats Sidon only by {mean:+.2} dB SI-SDR: {}", if mean > 0.0 { "PASS" } else { "FAIL" }));
            }
        }
        if kind == "music" {
            out.push(match gaps.len() {
                0 => "music: Best vs Fast: n/a (no results)".to_string(),
                n => {
                    let mean = gaps.iter().sum::<f64>() / n as f64;
                    format!("music: Best beats Fast by {mean:+.2} dB SI-SDR (needs +3.00): {}", if mean >= 3.0 { "PASS" } else { "FAIL" })
                }
            });
        }
        let mut checked = 0;
        let mut worse = vec![];
        for r in &rs {
            let Some(base) = r.scores.first().and_then(|s| s.ecapa) else { continue };
            for (i, s) in r.scores.iter().enumerate().skip(1) {
                if let Some(e) = s.ecapa {
                    checked += 1;
                    if e < base {
                        worse.push(format!("{} {}", r.mix, METHODS.get(i).unwrap_or(&"?")));
                    }
                }
            }
        }
        out.push(match (checked, worse.is_empty()) {
            (0, _) => format!("{kind}: voice similarity: n/a (no ECAPA scores)"),
            (_, true) => format!("{kind}: every result's voice similarity >= the input's: PASS"),
            (_, false) => format!("{kind}: voice similarity below the input's: {}: FAIL", worse.join(", ")),
        });
    }
    out
}

fn wavs_in(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wav")))
        .collect();
    v.sort();
    if v.is_empty() {
        return Err(format!("{}: no WAV files", dir.display()));
    }
    Ok(v)
}

fn mono_wav(x: &[f64], rate: u32) -> Wav {
    Wav { rate, channels: 1, samples: x.iter().map(|v| *v as f32).collect() }
}

fn eval_cmd(args: &Args, json_out: bool) -> Result<(), Failure> {
    let clean_dir = args.opt("--clean").ok_or_else(|| Failure::Usage(format!("audio-isolate eval needs --clean\n{USAGE}")))?;
    let out_dir = PathBuf::from(args.opt("--out").ok_or_else(|| Failure::Usage(format!("audio-isolate eval needs --out\n{USAGE}")))?);
    let mut kinds: Vec<(&str, Vec<PathBuf>)> = vec![];
    for (kind, flag) in [("noise", "--noise"), ("music", "--music")] {
        if let Some(d) = args.opt(flag) {
            kinds.push((kind, wavs_in(Path::new(d))?));
        }
    }
    if kinds.is_empty() {
        return Err(Failure::Usage(format!("audio-isolate eval needs --noise or --music\n{USAGE}")));
    }
    let cleans = wavs_in(Path::new(clean_dir))?;
    std::fs::create_dir_all(&out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    let (host, sep) = worker();
    // `--restore`: the Sidon-only and Best + Restore columns.
    let rest = effectcraft_aibridge::enhance::SidonRestorer::with_host(host.clone());
    let rows = run_eval(&cleans, &kinds, &out_dir, Some(&sep), args.flag("--restore").then_some(&rest as &dyn Restorer), Some(&host));
    host.stop();
    let rows = rows?;
    let mut table = header().join("\t");
    for r in &rows {
        table.push('\n');
        table.push_str(&cells(r).join("\t"));
    }
    table.push('\n');
    let tsv = out_dir.join("results.tsv");
    std::fs::write(&tsv, &table).map_err(|e| format!("{}: {e}", tsv.display()))?;
    let acc = acceptance(&rows);
    let errors: Vec<String> =
        rows.iter().flat_map(|r| r.scores.iter().zip(METHODS).filter_map(move |(s, m)| s.error.as_ref().map(|e| format!("{} {m}: {e}", r.mix)))).collect();
    if json_out {
        say!(
            "{}",
            json!({"table": tsv.display().to_string(), "header": header(), "rows": rows.iter().map(cells).collect::<Vec<_>>(), "acceptance": acc, "errors": errors})
        );
    } else {
        say!("{table}");
        for a in &acc {
            say!("{a}");
        }
        for e in &errors {
            say!("error: {e}");
        }
        say!("table: {}", tsv.display());
    }
    Ok(())
}

/// The evaluation over `cleans` × `kinds` × [`SNRS`] into `out_dir` (A/B WAV files per mix).
/// `sep` separates; `rest` restores (none: no `sidon` / `best_restore` results); `host` scores the
/// voices (none: no ECAPA column).
pub fn run_eval(
    cleans: &[PathBuf],
    kinds: &[(&str, Vec<PathBuf>)],
    out_dir: &Path,
    sep: Option<&dyn Separator>,
    rest: Option<&dyn Restorer>,
    host: Option<&MlHost>,
) -> Result<Vec<Row>, String> {
    let mut rows = vec![];
    for (ci, cp) in cleans.iter().enumerate() {
        let cw = read_wav(cp)?;
        let clean = cw.mono();
        let stem = cp.file_stem().map_or_else(|| format!("clean{ci}"), |s| s.to_string_lossy().into_owned());
        for (ki, (kind, files)) in kinds.iter().enumerate() {
            for (si, snr) in SNRS.iter().enumerate() {
                let seed = ((ci as u64) << 32) | ((ki as u64) << 16) | si as u64;
                let Some(ip) = files.get(usize::try_from(mix64(seed ^ 0xA5A5) % files.len().max(1) as u64).unwrap_or(0)) else { continue };
                let iw = read_wav(ip)?;
                let interferer = resample_linear(&iw.mono(), iw.rate, cw.rate);
                let mix = make_mix(&clean, &interferer, *snr, seed);
                let name = format!("{stem}-{kind}-{snr:.0}db");
                let dir = out_dir.join(&name);
                std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
                let clean_path = dir.join("clean.wav");
                write_wav(&clean_path, &mono_wav(&clean, cw.rate))?;
                let mix_wav = mono_wav(&mix, cw.rate);
                let minutes = clean.len() as f64 / f64::from(cw.rate.max(1)) / 60.0;
                let mut scores = vec![];
                let mut paths = vec![];
                for m in METHODS {
                    let path = dir.join(format!("{m}.wav"));
                    let t = Instant::now();
                    let result = match m {
                        "input" => Ok(mix_wav.clone()),
                        // Without a restorer these two aren't run.
                        "sidon" | "best_restore" if rest.is_none() => {
                            scores.push(Score::default());
                            paths.push(None);
                            continue;
                        }
                        "sidon" => sidon_only(&mix_wav, rest),
                        _ => {
                            let mode = if m == "fast" { 0 } else { 1 };
                            isolate_with(&mix_wav, &Opts { mode, restore: m == "best_restore", ..Opts::default() }, sep, rest)
                        }
                    };
                    let secs = (m != "input").then(|| t.elapsed().as_secs_f64());
                    match result {
                        Ok(w) => {
                            write_wav(&path, &w)?;
                            scores.push(Score { si_sdr: Some(si_sdr(&w.mono(), &clean)), s_per_min: secs.map(|s| s / minutes.max(1e-9)), ..Score::default() });
                            paths.push(Some(path));
                        }
                        Err(e) => {
                            scores.push(Score { error: Some(e), ..Score::default() });
                            paths.push(None);
                        }
                    }
                }
                if let Some(h) = host {
                    let have: Vec<PathBuf> = paths.iter().flatten().cloned().collect();
                    match h.voice_similarity(&clean_path, &have) {
                        Ok(sc) => {
                            let mut it = sc.into_iter();
                            for (s, p) in scores.iter_mut().zip(&paths) {
                                if p.is_some() {
                                    s.ecapa = it.next().map(f64::from);
                                }
                            }
                        }
                        Err(e) => note!("audio-isolate eval: {name}: voice similarity: {e}"),
                    }
                }
                note!("audio-isolate eval: {name} done");
                rows.push(Row { mix: name, kind: (*kind).to_string(), snr_db: *snr, scores });
            }
        }
    }
    Ok(rows)
}

/// `w` through the restorer alone (no isolation), at its rate and channel count.
pub fn sidon_only(w: &Wav, rest: Option<&dyn Restorer>) -> Result<Wav, String> {
    let r = rest.ok_or("Sidon only needs --restore")?;
    let stereo = to_stereo(w)?;
    let y = r.restore(&RestoreReq { audio: &stereo, rate: w.rate }, &|| false)?;
    if y.len() != stereo.len() {
        return Err(format!("the restorer returned {} samples for {}", y.len(), stereo.len()));
    }
    let samples = if w.channels == 1 { y.chunks(2).map(|f| f.first().copied().unwrap_or(0.0)).collect() } else { y };
    Ok(Wav { rate: w.rate, channels: w.channels, samples })
}

/// `audio-isolate …` (see the module docs).
pub fn run(args: &Args, json_out: bool) -> Result<(), Failure> {
    match args.pos.first().map(String::as_str) {
        Some("eval") => eval_cmd(args, json_out),
        Some("bench") => super::audio_isolate_bench::run(args, json_out),
        Some(_) => isolate_cmd(args, json_out),
        None => Err(Failure::Usage(USAGE.into())),
    }
}

#[cfg(test)]
#[path = "audio_isolate_tests.rs"]
mod tests;

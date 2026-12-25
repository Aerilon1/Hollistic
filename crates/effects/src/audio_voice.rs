//! Voice Isolation (`ec.audio.voiceisolation`, Effect ▸ Audio, cached class): the dialogue pulled out of noise, wind, traffic and
//! room tone, or (Output Background) only what is behind it, for re-dubbing.
//!
//! The render ([`CachedAudio::render`]) sends a chunk to the installed separator (the ML worker's
//! `separate`, Fast = DeepFilterNet3), then [`post`] (the Voice High-Pass, the optional de-esser),
//! and caches the **voice** only. Everything else is live in [`CachedAudio::mix`], with the
//! background `b = dry − v`: Voice `v + (1 − a)·b`, Background `b + (1 − a)·v`, Both
//! `v·g_v + b·g_b`. Amount 0 is the dry input exactly. Until a chunk is ready the layer plays
//! the dry sound (a background render, no realtime lane).
//!
//! Popups are append-only (their index is stored). Best (index 1): the separation
//! network pulls the voice out of music and effects, then DeepFilterNet3 cleans what noise is left
//! (`separate {model: "htdemucs", mode: "best"}`); its cache key names both models.
//! The cleanup is ClearVoice's MossFormer2 SE 48K denoiser now, not DeepFilterNet3
//! (the A/B); the request is the same, the key `htdemucs-vocals+clearvoice`, so cached Best
//! voices render once more and saved Best instances (index 1) get the new voice. A missing
//! ClearVoice export fails the chunk with its install hint (no DFN3 fallback).
//!
//! Music (index 2): the separation network alone (`separate {model: "htdemucs",
//! mode: "music"}`, no DeepFilterNet3 pass), so a singing voice keeps its breath and highs; Output
//! Background is then the instrumental. Its cache key names the one model.
//!
//! Dereverb: the render also runs the voice through the spectral dereverb
//! ([`crate::audio_dereverb`]) and caches both side by side ([`CachedAudio::channels`] 4: voice
//! L / R, dereverbed voice L / R); `dereverb` (0-100 %) blends them live, before Amount / Output.
//! The background stays `dry − voice` (the voice's room echo isn't moved into it).
//!
//! Restore (Off / On, a key parameter, off by default): the separated voice is
//! rebuilt by the installed restorer ([`AudioJob::restore`]: Sidon in the app) before the
//! high-pass and the de-esser ([`RESTORE_HELP`] says what it risks). With Restore on
//! an entry has a third stereo stem, the separated voice as it was before Restore (six samples
//! per frame): the background is `dry − ` that one, since a rebuilt voice doesn't cancel the
//! original (`dry − restored` kept the voice in Background and made Both the dry input).

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;

use crate::audio_dsp::Butterworth;
use crate::audio_rack::cached::{AudioJob, CachedAudio, RestoreReq, Seam, SeparateReq};
use crate::audio_rack::{RackEffect, Step, passthrough, pieces};
use crate::{EffectSpec, Params, num, p, popup, slider};

pub const ID: &str = "ec.audio.voiceisolation";
/// `mode` (append-only).
pub const MODES: [&str; 3] = ["Fast", "Best", "Music"]; // Best; Music
/// The separator model each mode asks for.
pub const MODE_MODELS: [&str; 3] = ["dfn3", "htdemucs", "htdemucs"];
/// The models each mode's output depends on ([`CachedAudio::model`], the cache key).
/// Best's second model is ClearVoice (was `htdemucs-vocals+dfn3`).
pub const MODE_KEYS: [&str; 3] = ["dfn3", "htdemucs-vocals+clearvoice", "htdemucs-vocals"];
/// `output` (append-only).
pub const OUTPUTS: [&str; 3] = ["Voice", "Background", "Both"];
/// `restore` (append-only).
pub const RESTORE: [&str; 2] = ["Off", "On"];
/// What Restore does and risks (shown under the effect's name while it is on).
pub const RESTORE_HELP: &str = "Rebuilds the voice with a generative model. It can make the speaker sound slightly different: compare before using it on dialogue that must stay true to the original.";
/// The hint under Voice Isolation's name while Mode is Fast: DeepFilterNet3 is a
/// noise suppressor, and on a music bed it made the voice less like the speaker (ECAPA
/// similarity 0.317 against the mix's 0.374; Best 0.469).
/// What each mode is for, from the A/B: Fast for steady noise, Best for
/// dialogue in noise or over other voices, Music for voice over music and singing.
pub const FAST_HINT: &str =
    "Fast removes steady noise (hiss, hum, fans); use Best for dialogue in noise or over other voices, Music when music is behind the voice.";
/// The hint while Mode is Best.
pub const BEST_HINT: &str = "Best is for dialogue in noise or over other voices: the voice is separated, then cleaned by a speech denoiser.";
/// The hint while Mode is Music.
pub const MUSIC_HINT: &str = "Music is for a voice over music and for singing: it keeps breaths and highs; Output Background is the instrumental.";
/// The hint per mode (popup index).
pub const MODE_HINTS: [&str; 3] = [FAST_HINT, BEST_HINT, MUSIC_HINT];

/// The notes shown under the effect's name for `mode` and `restore` (popup
/// indices), top to bottom: the Fast hint while Mode is Fast, the Restore warning while Restore
/// is on. every mode's hint ([`MODE_HINTS`]), not only Fast's.
pub fn notes(mode: u32, restore: u32) -> Vec<&'static str> {
    let mut v = vec![];
    if let Some(h) = MODE_HINTS.get(mode as usize) {
        v.push(*h);
    }
    if restore == 1 {
        v.push(RESTORE_HELP);
    }
    v
}
/// The restorer Restore adds to the cache key.
pub const RESTORE_MODEL: &str = "sidon";
/// The Voice High-Pass's default (Hz; 0 = off).
pub const HIGH_PASS_HZ: f64 = 80.0;
/// Seconds of input each 30 s cache chunk is rendered with on both sides. A cold
/// start of DeepFilterNet3 (its running normalisations, α 0.99 per 10 ms frame, and its recurrent
/// state) differs from one pass by −11 … −21 dB of the voice's level in its first second and
/// −30 … −46 dB by its fifth (measured with the real models, 2026-10-31). Around a seam of a 70 s
/// noisy-speech render the chunks differed from one pass by −23 dB of the voice's level with the
/// old 1 s, cropped, and by −34 dB with these settings (`ml` `live_chunk_seams_match_one_pass`).
pub const SEAM_CONTEXT_SECONDS: f64 = 5.0;
/// And the chunks crossfade over this many ms each side of a seam (no step left).
pub const SEAM_FADE_MS: u32 = 250;

/// What [`post`] does to the separated voice.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoicePost {
    /// A 24 dB/octave Butterworth high-pass at this frequency (≤ 0: none).
    pub high_pass_hz: f64,
    /// The shared de-esser (`audio_dyn::deess`, Speech Studio's).
    pub deess: bool,
}

/// The render's tail, shared by the effect and Speech Studio's "Isolate voice first": interleaved
/// `voice` with `channels` channels at `rate`, high-passed then de-essed in place.
pub fn post(voice: &mut [f32], channels: usize, rate: u32, opts: &VoicePost) {
    let ch = channels.max(1);
    let hp = opts.high_pass_hz.is_finite() && opts.high_pass_hz > 0.0 && opts.high_pass_hz < f64::from(rate) * 0.45;
    if !hp && !opts.deess {
        return;
    }
    for c in 0..ch {
        let mut x: Vec<f32> = voice.iter().skip(c).step_by(ch).copied().collect();
        if hp {
            let mut f = Butterworth::new(true, 4, f64::from(rate), opts.high_pass_hz);
            for v in &mut x {
                *v = f.tick(f64::from(*v)) as f32;
            }
        }
        if opts.deess {
            x = crate::audio_dyn::deess(&x, rate);
        }
        for (o, v) in voice.iter_mut().skip(c).step_by(ch).zip(x) {
            *o = v;
        }
    }
}

/// The post-processing `p` asks for.
pub fn post_of(p: &Params) -> VoicePost {
    let hz = p.f("voiceHighPass");
    VoicePost { high_pass_hz: if hz.is_finite() { hz } else { HIGH_PASS_HZ }, deess: p.b("deess") }
}

/// `ec.audio.voiceisolation` (see the module docs).
pub struct VoiceIsolation;

pub static VOICE_ISOLATION: VoiceIsolation = VoiceIsolation;

fn first(steps: &[Step]) -> Params {
    steps.first().map(|s| s.params.clone()).unwrap_or_default()
}

impl RackEffect for VoiceIsolation {
    fn spec(&self) -> EffectSpec {
        EffectSpec {
            id: ID,
            name: "Voice Isolation",
            category: "Audio",
            params: vec![
                p("mode", "Mode", Value::Enum(0), popup(&MODES)),
                p("amount", "Isolation Amount (%)", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
                p("output", "Output", Value::Enum(0), popup(&OUTPUTS)),
                p("voiceGain", "Voice Gain (dB)", num(0.0), slider(-60.0, 12.0, -24.0, 12.0, 1)),
                p("backgroundGain", "Background Gain (dB)", num(0.0), slider(-60.0, 12.0, -24.0, 12.0, 1)),
                p("voiceHighPass", "Voice High-Pass (Hz)", num(HIGH_PASS_HZ), slider(0.0, 400.0, 0.0, 300.0, 0)),
                p("deess", "De-ess", Value::Bool(false), ParamUi::Checkbox),
                // Live (not a key parameter).
                p("dereverb", "Dereverb (%)", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
                // Generative Restore (a key parameter; off by default, D-C2).
                p("restore", "Restore", Value::Enum(0), popup(&RESTORE)),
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

/// Restore is on in `p`.
pub fn restores(p: &Params) -> bool {
    p.e("restore") == 1
}

fn mode_model(p: &Params) -> &'static str {
    MODE_MODELS.get(p.e("mode") as usize).copied().unwrap_or("dfn3")
}

fn db(v: f64) -> f32 {
    if v.is_finite() { 10f64.powf(v.clamp(-120.0, 24.0) / 20.0) as f32 } else { 1.0 }
}

impl CachedAudio for VoiceIsolation {
    fn version(&self) -> u32 {
        // 2: four samples per frame (the voice and its dereverbed twin).
        // 3: chunks rendered with 5 s of context (was 1 s) and crossfaded.
        3
    }
    fn context(&self, _p: &Params, _rate: u32) -> f64 {
        SEAM_CONTEXT_SECONDS
    }
    fn seam(&self) -> Seam {
        Seam::Crossfade(SEAM_FADE_MS)
    }
    fn channels(&self, p: &Params) -> usize {
        // Restore on: and the separated voice for the background.
        if restores(p) { 6 } else { 4 }
    }
    fn key_params(&self) -> &'static [&'static str] {
        // And Restore.
        &["mode", "voiceHighPass", "deess", "restore"]
    }
    fn model(&self, p: &Params) -> Option<String> {
        // Per mode (Best names both of its models).
        let m = MODE_KEYS.get(p.e("mode") as usize).copied().unwrap_or("dfn3");
        // Where Best and Music run Fast (the worker said so this session), their sound is
        // Fast's: keyed as Fast, so a card with room for them later doesn't get Fast's sound.
        let m = if crate::audio_rack::cached::best_runs_fast() { MODE_KEYS[0] } else { m };
        // Restore's model too (off: the key as before).
        Some(if restores(p) { format!("{m}+{RESTORE_MODEL}") } else { m.to_string() })
    }
    fn render(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String> {
        let p = first(steps);
        if job.cancelled() {
            return Err("cancelled".into());
        }
        let model = mode_model(&p);
        let mode = MODES.get(p.e("mode") as usize).copied().unwrap_or("Fast").to_ascii_lowercase();
        let mut voice = job.separate(&SeparateReq { audio: input, rate, model, mode: &mode })?;
        if voice.len() != input.len() {
            return Err(format!("the separator returned {} samples for {}", voice.len(), input.len()));
        }
        // Restore after separation, before the high-pass and the de-esser. 1470
        // review: the separated voice stays for the background (`dry −` it).
        let mut background_voice = None;
        if restores(&p) {
            if job.cancelled() {
                return Err("cancelled".into());
            }
            let mut sv = voice.clone();
            post(&mut sv, 2, rate, &post_of(&p));
            background_voice = Some(sv);
            voice = job.restore(&RestoreReq { audio: &voice, rate })?;
            if voice.len() != input.len() {
                return Err(format!("the restorer returned {} samples for {}", voice.len(), input.len()));
            }
        }
        post(&mut voice, 2, rate, &post_of(&p));
        if job.cancelled() {
            return Err("cancelled".into());
        }
        // The dereverbed twin, side by side.
        let dv = crate::audio_dereverb::dereverb_interleaved(&voice, 2, rate, 0);
        job.progress(1.0);
        Ok(match &background_voice {
            Some(sv) => stems(&[&voice, &dv, sv]),
            None => side_by_side(&voice, &dv),
        })
    }
    fn mix(&self, dry: &[f32], wet: &[f32], steps: &[Step], out: &mut [f32]) {
        let frames = out.len() / 2;
        // Samples per entry frame: 4, or 6 with Restore's separated voice.
        let n_ch = wet.len().checked_div(frames).unwrap_or(4).max(4);
        pieces(steps, frames, |pc| {
            let a = (pc.lin("amount") / 100.0).clamp(0.0, 1.0) as f32;
            let output = pc.held().e("output");
            let (gv, gb) = (db(pc.lin("voiceGain")), db(pc.lin("backgroundGain")));
            // The Dereverb blend (0: the voice exactly).
            let r = pc.lin("dereverb");
            let r = if r.is_finite() { (r / 100.0).clamp(0.0, 1.0) as f32 } else { 0.0 };
            for i in pc.start * 2..pc.end * 2 {
                // Entry frame `i / 2`: voice L / R, then the dereverbed voice L / R (then, with
                // Restore, the separated voice L / R the background is taken from).
                let w = (i / 2) * n_ch + i % 2;
                let (Some(d), Some(v0), Some(o)) = (dry.get(i), wet.get(w), out.get_mut(i)) else { continue };
                let b = d - if n_ch >= 6 { wet.get(w + 4).unwrap_or(v0) } else { v0 };
                let v = match wet.get(w + 2) {
                    Some(v1) if r > 0.0 => v0 + r * (v1 - v0),
                    _ => *v0,
                };
                *o = match output {
                    // Both: the stems at their gains (Amount doesn't apply).
                    2 => v * gv + b * gb,
                    _ if a == 0.0 => *d,
                    1 => b + (1.0 - a) * v,
                    _ => v + (1.0 - a) * b,
                };
            }
        });
    }
}

/// Interleaved stereo `a` and `b` as one entry of four samples per frame.
pub fn side_by_side(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.chunks(2).zip(b.chunks(2)).flat_map(|(x, y)| x.iter().chain(y).copied()).collect()
}

/// Interleaved stereo `parts` as one entry of `2 · parts.len()` samples per
/// frame (the shortest part's length).
pub fn stems(parts: &[&[f32]]) -> Vec<f32> {
    let frames = parts.iter().map(|p| p.len() / 2).min().unwrap_or(0);
    let mut out = Vec::with_capacity(frames * 2 * parts.len());
    for f in 0..frames {
        for p in parts {
            out.extend_from_slice(p.get(f * 2..f * 2 + 2).unwrap_or(&[0.0, 0.0]));
        }
    }
    out
}

#[cfg(test)]
#[path = "audio_voice_tests.rs"]
mod tests;

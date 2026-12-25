//! The cached audio effect class.
//!
//! Some audio effects can't run block by block: Noise Reduction with a learned profile,
//! Convolution Reverb, Pitch Shift, Voice Isolation. They implement [`CachedAudio`] next to
//! their [`RackEffect`] (whose [`RackEffect::cached`] returns it): their output is rendered once in
//! the background over 30-second chunks (`effectcraft_render::audio::processed_audio`), stored in
//! the `processedAudio` cache and read by the mixdown, which hands the dry and the processed
//! signal to [`CachedAudio::mix`] with the live parameters. Until a chunk is ready the layer
//! plays the dry sound; an export builds what is missing first and never writes the dry sound.
//!
//! A cached row's [`RackEffect::process`] is never called by the mixdown (a pass-through body)
//! and its [`RackEffect::layers_only`] is `true`: on a bus it passes the audio through.
//!
//! The test effects ([`TEST_ID`], [`TEST_FAIL_ID`]) are made known only by test code
//! ([`install_test_effects`]), never the registry.

use crate::audio_rack::{self, RackEffect, Step, passthrough, pieces};
use crate::{EffectSpec, ParamSpec, Params};
use effectcraft_project::{ParamUi, Value};

/// The background job a cached render runs in.
pub trait AudioJob {
    /// How far the render is (0 … 1).
    fn progress(&self, fraction: f32);
    /// The job was cancelled: stop and return an error.
    fn cancelled(&self) -> bool;
    /// The voice of `req.audio` through the installed [`Separator`] (the ML
    /// worker in the app; a stand-in in the regression CPU tier); none installed: an error.
    fn separate(&self, req: &SeparateReq) -> Result<Vec<f32>, String> {
        match separator() {
            Some(s) => s.separate(req, &|| self.cancelled()),
            None => Err("no AI worker in this session".into()),
        }
    }
    /// `req.audio` rebuilt by the installed [`Restorer`] (Voice Isolation's
    /// Restore: Sidon in the app); none installed: an error.
    fn restore(&self, req: &RestoreReq) -> Result<Vec<f32>, String> {
        match restorer() {
            Some(r) => r.restore(req, &|| self.cancelled()),
            None => Err("Restore isn't available in this session (it needs the desktop app's AI runtime)".into()),
        }
    }
}

/// What a cached render asks a [`Restorer`]: interleaved stereo `audio` at `rate`.
#[derive(Clone, Copy, Debug)]
pub struct RestoreReq<'a> {
    pub audio: &'a [f32],
    pub rate: u32,
}

/// A generative voice restorer: the result has the request's rate and length
/// (interleaved stereo).
pub trait Restorer: Send + Sync {
    fn restore(&self, req: &RestoreReq, cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, String>;
}

fn restorer_slot() -> &'static std::sync::RwLock<Option<std::sync::Arc<dyn Restorer>>> {
    static S: std::sync::OnceLock<std::sync::RwLock<Option<std::sync::Arc<dyn Restorer>>>> = std::sync::OnceLock::new();
    S.get_or_init(|| std::sync::RwLock::new(None))
}

/// Install (or remove) the process-wide restorer.
pub fn set_restorer(r: Option<std::sync::Arc<dyn Restorer>>) {
    match restorer_slot().write() {
        Ok(mut g) => *g = r,
        Err(e) => *e.into_inner() = r,
    }
}

/// The installed restorer.
pub fn restorer() -> Option<std::sync::Arc<dyn Restorer>> {
    match restorer_slot().read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

/// What a cached render asks a [`Separator`]: interleaved stereo `audio` at
/// `rate`, through separator `model` in `mode`.
#[derive(Clone, Copy, Debug)]
pub struct SeparateReq<'a> {
    pub audio: &'a [f32],
    pub rate: u32,
    pub model: &'a str,
    pub mode: &'a str,
}

/// Splits voice from background (Voice Isolation): the result is the voice,
/// interleaved stereo at the request's rate and length.
pub trait Separator: Send + Sync {
    fn separate(&self, req: &SeparateReq, cancelled: &dyn Fn() -> bool) -> Result<Vec<f32>, String>;
}

fn separator_slot() -> &'static std::sync::RwLock<Option<std::sync::Arc<dyn Separator>>> {
    static S: std::sync::OnceLock<std::sync::RwLock<Option<std::sync::Arc<dyn Separator>>>> = std::sync::OnceLock::new();
    S.get_or_init(|| std::sync::RwLock::new(None))
}

/// Install (or remove) the process-wide separator.
pub fn set_separator(s: Option<std::sync::Arc<dyn Separator>>) {
    match separator_slot().write() {
        Ok(mut g) => *g = s,
        Err(e) => *e.into_inner() = s,
    }
}

/// What a Voice Isolation Best (or Music) chunk that ran Fast instead says to the user.
pub const FELL_BACK: &str = "Voice Isolation used Fast: Best needs more graphics memory than this card has";

/// Best (or Music) ran Fast in this session: Voice Isolation keys them as Fast from then on.
static BEST_RUNS_FAST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

thread_local! {
    /// The separator call on this thread ran Fast instead (taken by the chunk's build).
    static FELL_HERE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A [`Separator`] ran Fast for a chunk asked of another separator ([`FELL_BACK`]); called
/// on the thread that asked.
pub fn note_fell_back() {
    BEST_RUNS_FAST.store(true, std::sync::atomic::Ordering::Relaxed);
    FELL_HERE.with(|f| f.set(true));
}

/// The flag of [`best_runs_fast`] restored (the processed-audio cache remembered it).
pub fn note_best_runs_fast() {
    BEST_RUNS_FAST.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the separator call on this thread fell back since the last time asked.
pub fn take_fell_back_here() -> bool {
    FELL_HERE.with(|f| f.replace(false))
}

/// Whether Best (or Music) has run Fast in this session ([`note_fell_back`]).
pub fn best_runs_fast() -> bool {
    KEYED.with(|k| k.get()).unwrap_or_else(|| BEST_RUNS_FAST.load(std::sync::atomic::Ordering::Relaxed))
}

thread_local! {
    /// [`keyed_as`]'s override of [`best_runs_fast`] on this thread.
    static KEYED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `f` run with [`best_runs_fast`] reading `fast` on this thread (the keys a chunk asked
/// before or after the session found Best runs Fast are both the same request).
pub fn keyed_as<R>(fast: bool, f: impl FnOnce() -> R) -> R {
    let before = KEYED.with(|k| k.replace(Some(fast)));
    let r = f();
    KEYED.with(|k| k.set(before));
    r
}

/// A Best (or Music) chunk ran what it asked for: those modes are keyed as themselves
/// again (the card has room after all).
pub fn note_ran_as_asked() {
    BEST_RUNS_FAST.store(false, std::sync::atomic::Ordering::Relaxed);
}

/// tests: forget [`best_runs_fast`].
pub fn reset_best_runs_fast() {
    BEST_RUNS_FAST.store(false, std::sync::atomic::Ordering::Relaxed);
}

/// The installed separator.
pub fn separator() -> Option<std::sync::Arc<dyn Separator>> {
    match separator_slot().read() {
        Ok(g) => g.clone(),
        Err(e) => e.into_inner().clone(),
    }
}

/// How a cached effect's chunks meet ([`CachedAudio::seam`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seam {
    /// Each chunk is cropped to its own span.
    Crop,
    /// Each chunk keeps this many ms more on both sides and the reader crossfades (a raised
    /// cosine, `audio_pitch::seam_weights`) across the seam.
    Crossfade(u32),
}

/// An audio effect whose output is rendered ahead and cached (see the module docs).
pub trait CachedAudio: Sync {
    /// Bumped when the rendered output changes for the same parameters (old entries stop matching).
    fn version(&self) -> u32;
    /// The parameters that change the rendered entry. Every other parameter is live: it only feeds
    /// [`CachedAudio::mix`], so changing it never renders again.
    fn key_params(&self) -> &'static [&'static str];
    /// Seconds of input before and after a chunk the render needs (its memory), at `rate` with `p`.
    fn context(&self, _p: &Params, _rate: u32) -> f64 {
        1.0
    }
    /// The model the render uses, if any (part of the key).
    fn model(&self, _p: &Params) -> Option<String> {
        None
    }
    /// Render interleaved stereo `input` at `rate`: the result has the input's length. `steps` are
    /// the parameters over the input ([`Step`]).
    fn render(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String>;
    /// How chunks meet: cropped (the default; the context makes them agree) or
    /// crossfaded over `ms` each side (an effect whose state never settles, a phase vocoder).
    fn seam(&self) -> Seam {
        Seam::Crop
    }
    /// The id of a Layer parameter whose layer's audio the render also reads (from
    /// that layer's In point, effects applied, its audio switch ignored), with key parameters `p`;
    /// the entries are keyed by that layer too. `None`: no such input (the default).
    fn aux_layer(&self, _p: &Params) -> Option<&'static str> {
        None
    }
    /// The most seconds of [`CachedAudio::aux_layer`]'s audio the render reads.
    fn aux_seconds(&self, _p: &Params) -> f64 {
        0.0
    }
    /// [`CachedAudio::render`] with the aux layer's interleaved stereo audio (`None`:
    /// no layer chosen, or the effect has none). Default: [`CachedAudio::render`].
    fn render_aux(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step], _aux: Option<&[f32]>) -> Result<Vec<f32>, String> {
        self.render(job, input, rate, steps)
    }
    /// Samples per frame of a rendered entry: 2 (interleaved stereo, the default)
    /// or an even number above it (stereo stems side by side: Voice Isolation's voice and its
    /// dereverbed voice). [`CachedAudio::render`] returns that many per input frame and
    /// [`CachedAudio::mix`]'s `wet` has that many; `dry` and `out` stay stereo. `p`: the key
    /// parameters as they stand (Voice Isolation's Restore adds a stem).
    fn channels(&self, _p: &Params) -> usize {
        2
    }
    /// Mix the dry input and the rendered (`wet`) signal into `out` (all one length) with the
    /// live parameters `steps`. Default: the rendered signal.
    fn mix(&self, _dry: &[f32], wet: &[f32], _steps: &[Step], out: &mut [f32]) {
        let n = out.len().min(wet.len());
        out[..n].copy_from_slice(&wet[..n]);
    }
}

/// The cached class of rack effect `id`, if it is one.
pub fn get(id: &str) -> Option<&'static dyn CachedAudio> {
    audio_rack::get(id)?.cached()
}

/// Is `id` a cached effect?
pub fn is_cached(id: &str) -> bool {
    get(id).is_some()
}

// ---------------------------------------------------------------- the test effects

/// The test effect: a one-pole low-pass at `cutoff` Hz with 2 s of memory (the key parameter) and
/// a live `amount` (`dry + amount · (wet − dry)`: 0 is the dry input, bit for bit).
pub const TEST_ID: &str = "ec.audio.test.cached";
/// Its failing twin: every render fails with [`TEST_FAIL_MESSAGE`].
pub const TEST_FAIL_ID: &str = "ec.audio.test.cachedfail";
pub const TEST_FAIL_MESSAGE: &str = "the test effect always fails";

#[doc(hidden)]
pub struct TestCached {
    id: &'static str,
    fail: bool,
}

#[doc(hidden)]
pub static TEST_CACHED: TestCached = TestCached { id: TEST_ID, fail: false };
#[doc(hidden)]
pub static TEST_CACHED_FAIL: TestCached = TestCached { id: TEST_FAIL_ID, fail: true };

/// Make the test effects known to [`audio_rack::get`] (test code only; idempotent).
#[doc(hidden)]
pub fn install_test_effects() {
    audio_rack::install_test_effect(&TEST_CACHED);
    audio_rack::install_test_effect(&TEST_CACHED_FAIL);
}

/// The test effect's low-pass over `input` from a cleared state (the offline reference too).
pub fn test_lowpass(input: &[f32], rate: u32, cutoff: f64) -> Vec<f32> {
    let a = 1.0 - (-2.0 * std::f64::consts::PI * cutoff.max(0.01) / f64::from(rate.max(1))).exp();
    let mut y = [0.0f64; 2];
    let mut out = Vec::with_capacity(input.len());
    for fr in input.chunks(2) {
        for (c, v) in fr.iter().enumerate() {
            if let Some(s) = y.get_mut(c) {
                *s += a * (f64::from(*v) - *s);
                out.push(*s as f32);
            }
        }
    }
    out
}

impl RackEffect for TestCached {
    fn spec(&self) -> EffectSpec {
        let p = |id, default| ParamSpec { id, name: id, default, ui: ParamUi::Number };
        EffectSpec {
            id: self.id,
            name: if self.fail { "Test Cached Fail" } else { "Test Cached" },
            category: "Audio",
            params: vec![p("cutoff", Value::Scalar(1000.0)), p("amount", Value::Scalar(1.0))],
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

impl CachedAudio for TestCached {
    fn version(&self) -> u32 {
        1
    }
    fn key_params(&self) -> &'static [&'static str] {
        &["cutoff"]
    }
    fn context(&self, _: &Params, _: u32) -> f64 {
        2.0
    }
    fn render(&self, job: &dyn AudioJob, input: &[f32], rate: u32, steps: &[Step]) -> Result<Vec<f32>, String> {
        if self.fail {
            return Err(TEST_FAIL_MESSAGE.to_string());
        }
        if job.cancelled() {
            return Err("cancelled".to_string());
        }
        let cutoff = steps.first().map_or(1000.0, |s| s.params.f("cutoff"));
        job.progress(1.0);
        Ok(test_lowpass(input, rate, cutoff))
    }
    fn mix(&self, dry: &[f32], wet: &[f32], steps: &[Step], out: &mut [f32]) {
        let frames = out.len() / 2;
        pieces(steps, frames, |pc| {
            let amount = pc.lin("amount") as f32;
            for i in pc.start * 2..pc.end * 2 {
                let (Some(d), Some(w), Some(o)) = (dry.get(i), wet.get(i), out.get_mut(i)) else { continue };
                // Equal samples (a pass-through span) stay the dry input exactly.
                *o = if *w == *d || amount == 0.0 {
                    *d
                } else if amount == 1.0 {
                    *w
                } else {
                    d + amount * (w - d)
                };
            }
        });
    }
}

#[cfg(test)]
mod audio_cached_tests {
    use super::*;

    #[test]
    fn cached_rows_are_layers_only() {
        install_test_effects();
        let ids: Vec<&str> = audio_rack::specs().iter().map(|s| s.id).chain([TEST_ID, TEST_FAIL_ID, "ec.audio.test.rackprobe"]).collect();
        let mut cached = 0;
        for id in ids {
            let Some(e) = audio_rack::get(id) else { continue };
            if e.cached().is_some() {
                cached += 1;
                assert!(e.layers_only(), "{id} is cached but plays on buses");
                assert!(audio_rack::layers_only(id), "{id}");
            }
        }
        assert!(cached >= 2);
        assert!(is_cached(TEST_ID) && !is_cached(crate::audio_eq::ID));
    }

    #[test]
    fn the_test_effect_mixes_its_amount_and_stays_out_of_the_registry() {
        install_test_effects();
        assert!(crate::find(TEST_ID).is_none() && audio_rack::specs().iter().all(|s| s.id != TEST_ID));
        let c = get(TEST_ID).expect("installed");
        let dry: Vec<f32> = (0..64).map(|i| ((i * 13 % 17) as f32 / 8.0) - 1.0).collect();
        let wet = test_lowpass(&dry, 48_000, 500.0);
        let step = |amount: f64| {
            let mut p = Params::default();
            p.values.insert("amount".into(), Value::Scalar(amount));
            vec![Step { at: 0, params: p }]
        };
        let mut out = vec![0.0; dry.len()];
        c.mix(&dry, &wet, &step(0.0), &mut out);
        assert_eq!(out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), dry.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
        c.mix(&dry, &wet, &step(1.0), &mut out);
        assert_eq!(out, wet);
        struct J;
        impl AudioJob for J {
            fn progress(&self, _: f32) {}
            fn cancelled(&self) -> bool {
                false
            }
        }
        let e = get(TEST_FAIL_ID).expect("installed").render(&J, &dry, 48_000, &step(1.0)).unwrap_err();
        assert_eq!(e, TEST_FAIL_MESSAGE);
    }
}

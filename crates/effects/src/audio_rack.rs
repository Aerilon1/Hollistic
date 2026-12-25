//! The audio effect framework ("rack effects"). New audio effects (EQ, dynamics,
//! utility, restoration, …) live in their own files and implement [`RackEffect`] instead of
//! adding arms to upstream's `audio_fx::process`. The mixdown (`effectcraft_render::audio`)
//! gives a rack effect its parameters as automation [`Step`]s on an absolute comp-sample grid,
//! through the pre-roll too, so keyframed parameters move smoothly (no block-sized steps), and it
//! compensates a lookahead effect's [`RackEffect::latency`].
//!
//! Rack ids keep the `ec.audio.` prefix, so `audio_fx::is_audio_effect` (and the compositor's
//! skip of audio effects) covers them unchanged; `audio_fx::process` and `audio_fx::preroll` don't
//! know them (their `_` arms), so nothing is processed twice.

use std::sync::RwLock;

use crate::audio_dsp::MAX_PREROLL;
use crate::{
    Buf, EffectCtx, EffectSpec, Params, audio_convreverb, audio_dyn, audio_eq, audio_fx, audio_fx2, audio_geq, audio_pitch, audio_restore, audio_side,
    audio_voice,
};

// The cached effect class (processed-audio cache).
#[path = "audio_cached.rs"]
pub mod cached;

/// Parameters that apply from frame `at` of the buffer on (interleaved stereo frames, not
/// samples). A rack effect's steps are sorted by `at`, the first is at 0, and the last may lie
/// at or past the buffer's end (the far end of the last segment). Between two steps the effect
/// interpolates each parameter (see [`pieces`] and [`crate::audio_dsp::Ramp`]).
#[derive(Clone, Debug, Default)]
pub struct Step {
    pub at: usize,
    pub params: Params,
}

/// An audio effect run by the framework.
pub trait RackEffect: Sync {
    /// Its registry entry (id `ec.audio.…`, category "Audio", video passes through: use
    /// [`passthrough`] as `render`).
    fn spec(&self) -> EffectSpec;
    /// Seconds of input history its filters need to settle (the max of
    /// [`crate::audio_dsp::settle_seconds`] over its active filters). The framework adds the
    /// latency and caps the total at [`MAX_PREROLL`] (see [`preroll_at`]).
    fn preroll(&self, p: &Params, rate: u32) -> f64;
    /// Frames its output lags its input (a lookahead): the mixdown renders this many more frames and
    /// drops them at the head, so the effect stays in sync with the picture.
    fn latency(&self, _p: &Params, _rate: u32) -> usize {
        0
    }
    /// The grid (frames) the host starts the effect's buffer on, in comp
    /// samples (a multiple of it, less the latency of the effects before it): an effect that
    /// analyses fixed blocks of its buffer (Click Removal) then sees the same blocks in any split
    /// and on a stretched layer, whose `start` (layer time) doesn't move with the buffer's frames.
    fn grid(&self, _p: &Params, _rate: u32) -> usize {
        1
    }
    /// The effect needs a layer's whole span (a processed-audio cache, a whole-clip
    /// analysis), so on a track or master bus it passes the audio through unchanged (decision D-T5).
    fn layers_only(&self) -> bool {
        false
    }
    /// The effect's cached class: its output is rendered ahead into the
    /// processed-audio cache and the mixdown never calls [`RackEffect::process`] (keep it a
    /// pass-through), and [`RackEffect::layers_only`] must return `true`.
    fn cached(&self) -> Option<&dyn cached::CachedAudio> {
        None
    }
    /// Process interleaved stereo `buf` (L R L R …) at `rate` Hz from a cleared state. `steps`
    /// as in [`Step`]; `start` is the layer time (seconds) of the first frame.
    fn process(&self, steps: &[Step], buf: &mut [f32], rate: u32, start: f64);
    /// The id of the effect's Layer parameter that names its sidechain key (Auto
    /// Duck's `sidechain`), `None` for an effect without one.
    fn sidechain_param(&self) -> Option<&'static str> {
        None
    }
    /// [`RackEffect::process`] with the sidechain key's audio: interleaved stereo,
    /// frame for frame with `buf` (the same comp samples); `None` when there is no key (none set, a
    /// missing or muted key, a cycle). Effects without a sidechain ignore it.
    fn process_keyed(&self, steps: &[Step], buf: &mut [f32], _key: Option<&[f32]>, rate: u32, start: f64) {
        self.process(steps, buf, rate, start)
    }
}

/// The render function of a rack effect: audio effects leave the picture alone.
pub fn passthrough(_: &EffectCtx, b: Buf) -> Buf {
    b
}

/// The built-in rack effects, one row per effect (id, effect). Real effects add
/// their rows here, and each needs its `i18n/effects.rs` row.
static TABLE: &[(&str, &dyn RackEffect)] = &[
    // Audio dynamics.
    (audio_dyn::LIMITER_ID, &audio_dyn::Limiter),
    (audio_dyn::DEESSER_ID, &audio_dyn::Deesser),
    (audio_dyn::EXPANDER_ID, &audio_dyn::Expander),
    (audio_dyn::MULTIBAND_ID, &audio_dyn::Multiband),
    (audio_dyn::STEREO_WIDTH_ID, &audio_dyn::StereoWidth),
    // Audio utility effects.
    (audio_fx2::MULTITAP_ID, &audio_fx2::MultiTap),
    (audio_fx2::PHASER_ID, &audio_fx2::Phaser),
    (audio_fx2::WAH_ID, &audio_fx2::Wah),
    // The EQ.
    (audio_eq::ID, &audio_eq::Eq),
    // The Graphic EQ.
    (audio_geq::ID, &audio_geq::GraphicEq),
    // Audio restoration and Convolution Reverb.
    (audio_restore::NOISE_ID, &audio_restore::NOISE_REDUCTION),
    (audio_restore::HUM_ID, &audio_restore::HumRemoval),
    (audio_restore::DECLICK_ID, &audio_restore::Declick),
    (audio_restore::DECLIP_ID, &audio_restore::Declip),
    (audio_convreverb::ID, &audio_convreverb::CONV_REVERB),
    // Pitch Shift.
    (audio_pitch::ID, &audio_pitch::PITCH_SHIFT),
    // Voice Isolation.
    (audio_voice::ID, &audio_voice::VOICE_ISOLATION),
    // Auto Duck (a sidechain key).
    (audio_side::AUTODUCK_ID, &audio_side::AutoDuck),
];

/// Rack effects that test code installed ([`install_test_effect`]). Never part of [`specs`].
static TEST_EFFECTS: RwLock<Vec<(&'static str, &'static dyn RackEffect)>> = RwLock::new(Vec::new());

/// The rack effect with `id`, if `id` is one.
pub fn get(id: &str) -> Option<&'static dyn RackEffect> {
    if let Some((_, e)) = TABLE.iter().find(|(i, _)| *i == id) {
        return Some(*e);
    }
    let list = TEST_EFFECTS.read().unwrap_or_else(|e| e.into_inner());
    list.iter().find(|(i, _)| *i == id).map(|(_, e)| *e)
}

/// The registry entries of the built-in rack effects (test effects never appear here).
pub fn specs() -> Vec<EffectSpec> {
    TABLE.iter().map(|(_, e)| e.spec()).collect()
}

/// Make a test-only rack effect known to [`get`] (process-wide; installing it again is a no-op).
/// Only test code calls this: the effect isn't in the registry, the menus or [`specs`].
#[doc(hidden)]
pub fn install_test_effect(effect: &'static dyn RackEffect) {
    let id = effect.spec().id;
    let mut list = TEST_EFFECTS.write().unwrap_or_else(|e| e.into_inner());
    if !list.iter().any(|(i, _)| *i == id) {
        list.push((id, effect));
    }
}

/// Seconds of pre-roll effect `id` needs at `rate` with `p`: a rack effect's settle time plus its
/// latency, capped at [`MAX_PREROLL`]; any other audio effect's `audio_fx::preroll`.
pub fn preroll_at(id: &str, p: &Params, rate: u32) -> f64 {
    match get(id) {
        Some(e) => {
            let settle = e.preroll(p, rate);
            let settle = if settle.is_finite() { settle.max(0.0) } else { MAX_PREROLL };
            let lat = if rate > 0 { e.latency(p, rate) as f64 / rate as f64 } else { 0.0 };
            (settle + lat).min(MAX_PREROLL)
        }
        None => audio_fx::preroll(id, p),
    }
}

/// Effect `id` only works on layers and passes through on a bus
/// ([`RackEffect::layers_only`]; never for upstream's audio effects).
pub fn layers_only(id: &str) -> bool {
    get(id).is_some_and(|e| e.layers_only())
}

/// The Layer parameter of effect `id` that names its sidechain key, if it has one.
pub fn sidechain_param(id: &str) -> Option<&'static str> {
    get(id).and_then(|e| e.sidechain_param())
}

/// Frames effect `id`'s output lags its input (0 for upstream's audio effects).
pub fn latency(id: &str, p: &Params, rate: u32) -> usize {
    get(id).map_or(0, |e| e.latency(p, rate))
}

/// The buffer grid effect `id` asks for ([`RackEffect::grid`]; 1 for
/// upstream's audio effects).
pub fn grid(id: &str, p: &Params, rate: u32) -> usize {
    get(id).map_or(1, |e| e.grid(p, rate).max(1))
}

/// Frames per parameter sub-block: rack effects recompute their coefficients this often.
pub const SUB_BLOCK: usize = 16;

/// One sub-block of a buffer: frames `start .. end`, the steps it lies between and how far
/// (`x`, 0 … 1) it is from `a` to `b`. After the last step `b` is `a` and `x` is 0.
pub struct Piece<'a> {
    pub start: usize,
    pub end: usize,
    pub a: &'a Params,
    pub b: &'a Params,
    pub x: f64,
}

impl Piece<'_> {
    /// Parameter `id` (a number) here, interpolated linearly (gains in dB, Q, percentages).
    pub fn lin(&self, id: &str) -> f64 {
        crate::audio_dsp::Ramp::linear(self.a.f(id), self.b.f(id)).at(self.x)
    }
    /// Parameter `id` here, interpolated in log2 (frequencies).
    pub fn log(&self, id: &str) -> f64 {
        crate::audio_dsp::Ramp::log(self.a.f(id), self.b.f(id)).at(self.x)
    }
    /// A switch or popup parameter: the value of the step the piece starts after (no ramp).
    pub fn held(&self) -> &Params {
        self.a
    }
}

/// Split `frames` frames into [`SUB_BLOCK`]-frame pieces, each inside one segment between two
/// steps (pieces start on the steps, so they sit on the same absolute grid in every block), and
/// call `f` for each in order. The first step also covers any frames before it; with no steps
/// nothing is called (the mixdown always passes at least one).
pub fn pieces<'a>(steps: &'a [Step], frames: usize, mut f: impl FnMut(Piece<'a>)) {
    let mut s = 0usize;
    for (k, a) in steps.iter().enumerate() {
        let next = steps.get(k + 1);
        let a_at = if k == 0 { 0 } else { a.at.min(s) };
        let seg_end = next.map_or(frames, |b| b.at).min(frames);
        let (b, len) = match next {
            Some(b) if b.at > a_at => (b, (b.at - a_at) as f64),
            _ => (a, 0.0),
        };
        while s < seg_end {
            let e = (s + SUB_BLOCK).min(seg_end);
            let x = if len > 0.0 { (s - a_at) as f64 / len } else { 0.0 };
            f(Piece { start: s, end: e, a: &a.params, b: &b.params, x });
            s = e;
        }
        if s >= frames {
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effectcraft_keyframe::Value;

    /// A rack effect that only exists in these tests.
    struct Probe;
    impl RackEffect for Probe {
        fn spec(&self) -> EffectSpec {
            EffectSpec { id: "ec.audio.test.rackprobe", name: "Rack Probe", category: "Audio", params: vec![], render: passthrough, gpu: false, float: true }
        }
        fn preroll(&self, _: &Params, _: u32) -> f64 {
            0.25
        }
        fn latency(&self, _: &Params, _: u32) -> usize {
            480
        }
        fn process(&self, _: &[Step], _: &mut [f32], _: u32, _: f64) {}
    }
    static PROBE: Probe = Probe;

    fn rack_ids() -> Vec<&'static str> {
        install_test_effect(&PROBE);
        let mut ids: Vec<&'static str> = TABLE.iter().map(|(i, _)| *i).collect();
        ids.extend(TEST_EFFECTS.read().unwrap_or_else(|e| e.into_inner()).iter().map(|(i, _)| *i));
        ids
    }

    #[test]
    fn rack_ids_are_audio_effects() {
        for id in rack_ids() {
            assert!(audio_fx::is_audio_effect(id), "{id}");
            assert!(get(id).is_some(), "{id}");
            // Unknown to upstream's dispatch: `process` leaves the buffer as it is and `preroll` is 0.
            let p = Params::default();
            let orig: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
            let mut buf = orig.clone();
            audio_fx::process(id, &p, &mut buf, 48_000, 0.0);
            assert_eq!(buf, orig, "{id} is processed by audio_fx too");
            assert_eq!(audio_fx::preroll(id, &p), 0.0, "{id}");
        }
        // The table's ids are the specs' ids.
        for (id, e) in TABLE {
            assert_eq!(*id, e.spec().id);
        }
    }

    /// Every shipped rack effect keeps flat ids. (The mixdown now walks
    /// sub-groups, so a grouped `group/param` id works too; flat is only the convention.)
    #[test]
    fn rack_param_ids_are_flat() {
        for (id, e) in TABLE {
            for ps in e.spec().params {
                assert!(!ps.id.contains('/'), "{id}: {} is grouped", ps.id);
            }
        }
    }

    #[test]
    fn test_effects_stay_out_of_the_registry() {
        install_test_effect(&PROBE);
        assert!(specs().iter().all(|s| s.id != "ec.audio.test.rackprobe"));
        assert!(crate::find("ec.audio.test.rackprobe").is_none());
        // Installing twice keeps one row.
        install_test_effect(&PROBE);
        let n = TEST_EFFECTS.read().unwrap_or_else(|e| e.into_inner()).iter().filter(|(i, _)| *i == "ec.audio.test.rackprobe").count();
        assert_eq!(n, 1);
    }

    #[test]
    fn preroll_adds_latency_and_upstream_effects_keep_theirs() {
        install_test_effect(&PROBE);
        let p = Params::default();
        assert!((preroll_at("ec.audio.test.rackprobe", &p, 48_000) - 0.26).abs() < 1e-12);
        assert_eq!(latency("ec.audio.test.rackprobe", &p, 48_000), 480);
        let mut hl = Params::default();
        hl.values.insert("cutoffFrequency".into(), Value::Scalar(500.0));
        assert_eq!(preroll_at("ec.audio.highlowpass", &hl, 48_000), audio_fx::preroll("ec.audio.highlowpass", &hl));
        assert_eq!(latency("ec.audio.compressor", &p, 48_000), 0);
    }

    fn step(at: usize, g: f64) -> Step {
        let mut params = Params::default();
        params.values.insert("g".into(), Value::Scalar(g));
        Step { at, params }
    }

    #[test]
    fn pieces_follow_the_steps() {
        let steps = [step(0, 0.0), step(64, 64.0), step(128, 0.0)];
        let mut seen = vec![];
        pieces(&steps, 100, |p| seen.push((p.start, p.end, p.lin("g"))));
        // 16-frame pieces from each step; the value at each piece start is on the line.
        assert_eq!(seen.first(), Some(&(0, 16, 0.0)));
        assert!(seen.contains(&(16, 32, 16.0)) && seen.contains(&(64, 80, 64.0)) && seen.contains(&(80, 96, 48.0)));
        assert_eq!(seen.last(), Some(&(96, 100, 32.0)));
        let covered: usize = seen.iter().map(|(s, e, _)| e - s).sum();
        assert_eq!(covered, 100);
        // One step: constant, the whole buffer in pieces.
        let one = [step(0, 3.0)];
        let mut n = 0;
        pieces(&one, 40, |p| {
            assert_eq!(p.lin("g"), 3.0);
            n += p.end - p.start;
        });
        assert_eq!(n, 40);
        // A short segment (not a multiple of 16) ends its last piece on the next step.
        let odd = [step(0, 0.0), step(10, 10.0), step(74, 10.0)];
        let mut starts = vec![];
        pieces(&odd, 74, |p| starts.push(p.start));
        assert_eq!(starts, vec![0, 10, 26, 42, 58]);
    }
}

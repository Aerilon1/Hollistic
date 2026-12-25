//! The AI bridge: every model process Hollistic runs, and the AI runtime they use.
//!
//! - [`proc`]: one wrapper for JSON-lines child processes (spawn, routing by id, timeouts,
//!   cancel, idle stop, kill on drop).
//! - [`worker`]: [`worker::MlHost`], the process-wide handle to the ML worker exe.
//! - [`runtime`]: `runtime.json` and the folders it names ([`runtime::Runtime`]).
//! - Frame Blending ▸ AI: an [`effectcraft_render::ai::FrameInterpolator`] that synthesises
//!   in-between frames with RIFE in the ML worker's frame engine (`interp`, ONNX Runtime;
//!   float16). This side does everything around the network: scene-cut guard, pixel
//!   conversion, frame transport (float16 files in the folder shared with the worker),
//!   scheduling, timeouts, fallback and status.
//! - Interpret Footage ▸ AI Processing ([`process`], an
//!   [`effectcraft_render::ai::FrameProcessor`] that runs a footage item's chain (upscaling) on
//!   every decoded frame in the ML worker (`upscale`).
//! - [`speech`]: the speech recogniser behind Auto Captions and Remove Filler Words (the ML
//!   worker's `recognise` and `align`).
//!
//! On wasm32 no process runs: AI frame blending renders as Pixel Motion.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

// Frame analysis (Auto Clip, Remove Dead Frames ▸ FlowNetS) over the worker.
#[cfg(not(target_arch = "wasm32"))]
pub mod analyse;
// Remove Background's SAM 2.1 over the worker (`cutoutEmbed` / `cutoutDecode`).
#[cfg(not(target_arch = "wasm32"))]
pub mod cutout;
// The defaults of AI Engine ▸ Defaults and the Auto model choice.
pub mod defaults;
// Speech enhancement over the ML worker (Voice Isolation's Restore; Speech Studio sends the request itself).
#[cfg(not(target_arch = "wasm32"))]
pub mod enhance;
// The machine's NVIDIA cards and the second AI GPU's routing.
#[cfg(not(target_arch = "wasm32"))]
pub mod cards;
#[cfg(not(target_arch = "wasm32"))]
mod host;
#[cfg(not(target_arch = "wasm32"))]
mod pe;
pub mod pixels;
#[cfg(not(target_arch = "wasm32"))]
pub mod proc;
#[cfg(not(target_arch = "wasm32"))]
pub mod route;
// One long AI job across both cards.
#[cfg(not(target_arch = "wasm32"))]
pub mod split;
#[cfg(not(target_arch = "wasm32"))]
pub mod split_sidon;
// Interpret Footage ▸ AI Processing over the ML worker.
#[cfg(not(target_arch = "wasm32"))]
pub mod process;
// The AI queue view's data and the worker info the commands read.
#[cfg(not(target_arch = "wasm32"))]
pub mod queue;
pub mod runtime;
// A worker request's priority class.
#[cfg(not(target_arch = "wasm32"))]
pub mod sched;
// Voice isolation (the worker's `separate`).
#[cfg(not(target_arch = "wasm32"))]
pub mod separate;
// The English voice on the graphics card (the worker's `synthesise`, Dub to English).
#[cfg(not(target_arch = "wasm32"))]
pub mod tts;
// The AI runtime check (moved from effectcraft-regress) and the system check.
#[cfg(not(target_arch = "wasm32"))]
pub mod setup;
// The speech recogniser (Auto Captions, Remove Filler Words) over the ML worker.
#[cfg(not(target_arch = "wasm32"))]
pub mod speech;
#[cfg(not(target_arch = "wasm32"))]
pub mod worker;
// Which worker build runs on the card (sm_120a or sm_75).
#[cfg(not(target_arch = "wasm32"))]
pub mod worker_pick;

/// The interpolation models the AI panel offers (the ML worker's `interp` models).
pub const MODELS: &[&str] = effectcraft_ml_protocol::INTERP_MODELS;

/// Interpolation models the worker no longer has; a request naming one (Flow Retime's
/// popup of an old project stores GMFSS Fortuna by index) runs the AI Engine's model instead.
pub const RETIRED_MODELS: &[&str] = &["gmfss-union"];

/// What an interpolation model is called in the panels (`RIFE 4.25`).
pub fn model_label(model: &str) -> String {
    model.strip_prefix("rife").map_or_else(|| model.to_string(), |v| format!("RIFE {v}"))
}

/// Persisted in the config store as `ai.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct AiSettings {
    /// Off: AI frames fail (they hold the nearest frame and stop a render).
    pub enabled: bool,
    /// The interpolation model (`rife4.22`, …: [`MODELS`]). (Settings files of earlier versions
    /// also name the external frame engine's folder, `tasRoot` / `legacyFrameRoot`: ignored.)
    pub model: String,
    /// float16 inference (UHD always runs float32 at half scale).
    pub half: bool,
    /// RIFE ensemble (both directions averaged): slower, slightly steadier.
    pub ensemble: bool,
    /// Scene-cut guard: a pair more dissimilar than this (0…1) holds the nearest frame instead
    /// of morphing across the cut. 0 = off.
    pub cut_threshold: f32,
    /// Draft renders (scrubbing) use the model too; off = Frame Mix while scrubbing.
    pub scrub: bool,
    /// Unload the model from the ML worker after this many idle seconds (frees video memory).
    /// 0 = never.
    pub idle_secs: u64,
    /// The upscaler an Auto model choice means ([`defaults`]).
    pub default_upscaler: String,
}

impl Default for AiSettings {
    fn default() -> Self {
        AiSettings {
            enabled: true,
            model: effectcraft_ml_protocol::DEFAULT_INTERP_MODEL.into(),
            half: true,
            ensemble: false,
            cut_threshold: 0.35,
            scrub: true,
            idle_secs: 300,
            default_upscaler: effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL.into(),
        }
    }
}

impl AiSettings {
    /// Everything that changes interpolated pixels. (not the defaults of the Auto
    /// choices: changing them doesn't remake AI frames.)
    fn pixel_identity(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        // "cut-guard-2": the guard compares a pair with its neighbours.
        (self.enabled, &self.model, self.half, self.ensemble, self.cut_threshold.to_bits(), "cut-guard-2").hash(&mut h);
        h.finish()
    }
}

/// What AI frame blending is doing.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum State {
    /// AI frame blending is off (or unavailable on this platform).
    #[default]
    Off,
    /// Installed; the ML worker starts (and loads the model) with the first AI frame.
    Idle,
    Starting,
    Ready,
    /// Not available; AI frames fail (hold the nearest frame) until Restart (or Apply).
    Error(String),
}

#[derive(Clone, Debug, Default)]
pub struct Status {
    pub state: State,
    /// Where the model runs (`cuda:<GPU>` or `cpu`) and the ONNX Runtime line, once the worker
    /// answered.
    pub device: String,
    pub runtime: String,
    /// The registry id of the export that ran last (`rife4.22-fp16`) and its execution
    /// provider (`cuda` / `cpu`).
    pub model: String,
    pub provider: String,
    /// Frames interpolated, pairs held across a scene cut, frames that failed (they hold the
    /// nearest frame and stop a render; no Pixel Motion stands in).
    pub frames: u64,
    pub cuts: u64,
    pub fallbacks: u64,
    /// The worker's time for the last frame (ms: reading, the network, writing).
    pub last_ms: f64,
    /// The last error a frame reported (AI frames kept running).
    pub last_error: String,
    /// The ML worker's log.
    pub log: PathBuf,
}

/// Install (or reinstall with new settings) the AI interpolator for every renderer in the
/// process. The ML worker starts lazily with the first AI frame.
pub fn install(settings: AiSettings) {
    // And the footage processor (Interpret Footage ▸ AI Processing).
    #[cfg(not(target_arch = "wasm32"))]
    process::install(&settings);
    // And the Auto model choice (a snapshot of the defaults and the models on disk).
    defaults::install(&settings);
    // And the frame analyser.
    #[cfg(not(target_arch = "wasm32"))]
    analyse::install();
    // And the worker info (`ai.queue`, `ai.cancelJob`, `ai.freeGpuMemory`).
    #[cfg(not(target_arch = "wasm32"))]
    queue::install();
    // And the voice separator (Voice Isolation).
    #[cfg(not(target_arch = "wasm32"))]
    separate::install();
    #[cfg(not(target_arch = "wasm32"))]
    tts::install();
    // And the voice restorer (Voice Isolation's Restore).
    #[cfg(not(target_arch = "wasm32"))]
    enhance::install();
    #[cfg(not(target_arch = "wasm32"))]
    host::install(settings);
    #[cfg(target_arch = "wasm32")]
    let _ = settings;
}

/// Remove the interpolator.
pub fn uninstall() {
    defaults::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    process::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    analyse::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    queue::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    separate::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    tts::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    enhance::uninstall();
    #[cfg(not(target_arch = "wasm32"))]
    host::uninstall();
}

/// The installed interpolator's status.
pub fn status() -> Status {
    #[cfg(not(target_arch = "wasm32"))]
    return host::status();
    #[cfg(target_arch = "wasm32")]
    Status { state: State::Error("AI frame blending needs the desktop app".into()), ..Status::default() }
}

/// The installed settings.
pub fn settings() -> Option<AiSettings> {
    #[cfg(not(target_arch = "wasm32"))]
    return host::settings();
    #[cfg(target_arch = "wasm32")]
    None
}

/// Load `ai.json` (missing or unreadable: defaults).
pub fn parse_settings(json: Option<&str>) -> AiSettings {
    let mut s: AiSettings = json.and_then(|s| serde_json::from_str(s).ok()).unwrap_or_default();
    // An interpolation model the worker doesn't know (a deleted RIFE
    // version) reads as the default, RIFE 4.25.
    if !MODELS.contains(&s.model.as_str()) {
        s.model = effectcraft_ml_protocol::DEFAULT_INTERP_MODEL.into();
    }
    // A default upscaler no menu offers (a retired one) reads as the default.
    // Classic (no AI) is offered too.
    if !effectcraft_ml_protocol::OFFERED_UPSCALE_MODELS.contains(&s.default_upscaler.as_str())
        && !effectcraft_effects::ai_upscale::is_classic_id(&s.default_upscaler)
    {
        s.default_upscaler = effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL.into();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Settings files of earlier versions (with the external frame engine's
    /// folder, `tasRoot` / `legacyFrameRoot`) still load; the folder is dropped.
    #[test]
    fn settings_of_earlier_versions_still_load() {
        for old in [r#"{"tasRoot": "D:/frames", "model": "rife4.25"}"#, r#"{"legacyFrameRoot": "D:/frames", "model": "rife4.25", "half": false}"#] {
            let s = parse_settings(Some(old));
            assert_eq!(s.model, "rife4.25", "{old}");
            let js = serde_json::to_string(&s).unwrap_or_default();
            assert!(!js.contains("D:/frames") && !js.contains("Root"), "{js}");
            assert_eq!(parse_settings(Some(&js)), s);
        }
        assert!(!parse_settings(Some(r#"{"legacyFrameRoot": "x", "half": false}"#)).half);
        assert_eq!(parse_settings(None).model, effectcraft_ml_protocol::DEFAULT_INTERP_MODEL);
        assert!(MODELS.contains(&"rife4.22"));
        // labels.
        assert_eq!(model_label("rife4.25"), "RIFE 4.25");
        assert_eq!(model_label("rife4.22"), "RIFE 4.22");
        assert_eq!(model_label("other"), "other");
    }

    /// An `ai.json` from before the Defaults tab loads with the default upscaler and
    /// depth model; both survive a round trip (camelCase); they don't key AI frames.
    #[test]
    fn the_auto_defaults_load_round_trip_and_leave_ai_frames_alone() {
        let old = parse_settings(Some(r#"{"model": "rife4.25", "half": false, "idleSecs": 60}"#));
        assert_eq!(old.default_upscaler, "compact");
        assert_eq!(old.default_upscaler, effectcraft_ml_protocol::DEFAULT_UPSCALE_MODEL);
        assert_eq!(old.idle_secs, 60);
        let s = AiSettings { default_upscaler: "liveaction_span".into(), ..old.clone() };
        let js = serde_json::to_string(&s).unwrap_or_default();
        assert!(js.contains(r#""defaultUpscaler":"liveaction_span""#), "{js}");
        assert_eq!(parse_settings(Some(&js)), s);
        assert_eq!(s.pixel_identity(), old.pixel_identity(), "the Auto defaults don't remake AI frames");
        assert_ne!(AiSettings { half: true, ..old.clone() }.pixel_identity(), old.pixel_identity());
    }

    /// An `ai.json` whose `model` names a deleted RIFE version reads as
    /// `rife4.25`, the rest of it kept; the kept models stay as saved.
    #[test]
    fn ai_json_with_a_removed_rife_reads_as_425() {
        for old in [
            "rife4.22-lite",
            "rife4.25-lite",
            "rife4.25-heavy",
            "rife4.21",
            "rife4.20",
            "rife4.18",
            "rife4.17",
            "rife4.16-lite",
            "rife4.15-lite",
            "rife4.6",
            "gmfss-union", // GMFSS Fortuna is gone
            "nonsense",
        ] {
            let s = parse_settings(Some(&format!(r#"{{"model": "{old}", "idleSecs": 60}}"#)));
            assert_eq!(s.model, "rife4.25", "{old}");
            assert_eq!(s.idle_secs, 60, "{old}: the rest is kept");
        }
        for kept in ["rife4.22", "rife4.25"] {
            assert_eq!(parse_settings(Some(&format!(r#"{{"model": "{kept}"}}"#))).model, kept);
        }
    }

    /// An `ai.json` whose `defaultUpscaler` names a retired upscaler reads as
    /// Compact; an offered one stays as saved.
    #[test]
    fn a_retired_default_upscaler_reads_as_compact() {
        for old in effectcraft_ml_protocol::RETIRED_UPSCALE_MODELS {
            let s = parse_settings(Some(&format!(r#"{{"defaultUpscaler": "{old}", "idleSecs": 60}}"#)));
            assert_eq!((s.default_upscaler.as_str(), s.idle_secs), ("compact", 60), "{old}");
        }
        assert_eq!(parse_settings(Some(r#"{"defaultUpscaler": "animesharp4"}"#)).default_upscaler, "animesharp4");
    }

    /// Ensemble keys a RIFE model's AI frames, and so does the model.
    #[test]
    fn ensemble_keys_rife_frames() {
        let s = |model: &str, ensemble: bool| AiSettings { model: model.into(), ensemble, ..AiSettings::default() }.pixel_identity();
        assert_ne!(s("rife4.25", false), s("rife4.25", true));
        assert_ne!(s("rife4.22", false), s("rife4.25", false), "the model keys the frames");
    }
}

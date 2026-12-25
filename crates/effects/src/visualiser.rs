//! The audio visualisers' Audio Source: Audio Spectrum, Audio Waveform and Smooth
//! Spectrum read one layer's sound (Audio Layer, as before), the comp's mix as it plays (Sequence
//! Mix) or every layer's own sound summed (All Audio Layers). The parameter is appended to the
//! upstream effects' specs here ([`add_source_param`]), so `generate3/registry.rs` and their
//! scripting numbers (`ADBE AudSpect-0001` …) stay as they were; an instance saved before it reads
//! Audio Layer (the spec default). The renderer fetches the comp's sound
//! ([`crate::EffectHost::comp_audio`]); `effect.apply` picks Sequence Mix for a new visualiser on
//! a layer without sound of its own ([`follow_mix`]).

use effectcraft_keyframe::Value;
use effectcraft_project::ParamUi;
use effectcraft_project::mix_heard::{FROM_LAYER, FROM_MIX, OPTIONS, PARAM};

use crate::{EffectCtx, EffectSpec, ParamSpec, p, popup};

/// The effects with an Audio Source.
pub const WITH_SOURCE: [&str; 3] = ["ec.generate.audiospectrum", "ec.generate.audiowaveform", crate::smooth_spectrum::ID];

/// The Audio Source parameter (default Audio Layer: what every instance in earlier versions read).
pub fn source_param() -> ParamSpec {
    p(PARAM, "Audio Source", Value::Enum(FROM_LAYER), popup(&OPTIONS))
}

/// Append Audio Source to Audio Spectrum and Audio Waveform (upstream's specs) in the registry.
pub fn add_source_param(specs: &mut [EffectSpec]) {
    for s in specs.iter_mut().filter(|s| WITH_SOURCE.contains(&s.id) && !s.params.iter().any(|q| q.id == PARAM)) {
        s.params.push(source_param());
    }
}

/// Effect Controls hides Audio Layer while Audio Source reads the comp (`e`: a popup's value).
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32) -> Option<bool> {
    (param == "audioLayer").then(|| e(PARAM) == FROM_LAYER)
}

/// `frames` stereo sample frames (interleaved L R …) of what the visualiser listens to, from comp
/// time `start` seconds at `rate` Hz: Audio Layer's sound, or the comp's ([`crate::EffectHost::comp_audio`]).
/// `None`: no host, no layer picked, or nothing to hear.
pub fn samples(ctx: &EffectCtx, start: f64, frames: usize, rate: u32) -> Option<Vec<f32>> {
    let host = ctx.env.host?;
    match ctx.params.e(PARAM) {
        FROM_LAYER => host.audio(ctx.params.get("audioLayer")?.as_layer()?, start, frames, rate),
        from => host.comp_audio(from, start, frames, rate),
    }
}

/// A new visualiser `g` on a layer without sound of its own follows the comp's mix (a layer with
/// sound keeps drawing its own: the renderer reads it through Audio Layer ▸ None).
pub fn follow_mix(g: &mut effectcraft_project::PropGroup, own_sound: bool) {
    if !own_sound
        && WITH_SOURCE.contains(&g.match_id.as_str())
        && let Some(pr) = g.get_mut(PARAM)
        && matches!(pr.ui, ParamUi::Popup { .. })
    {
        pr.value = Value::Enum(FROM_MIX);
    }
}

/// The points "Fit to Frame Width" sets (`effect.fitToFrame`): the visualiser's line from the
/// frame's left edge to its right edge at its baseline (the middle of its Start and End Points'
/// heights), kept on the layer (`width`: the effect bounds' width). `frame`: the frame's left and
/// right edges at that height in effect space (`None`: the layer's own edges).
pub fn fit_points(start: [f64; 2], end: [f64; 2], width: f64, frame: Option<[f64; 2]>) -> ([f64; 2], [f64; 2]) {
    let y = (start[1] + end[1]) * 0.5;
    let w = if width.is_finite() { width.max(0.0) } else { 0.0 };
    let [a, b] = frame.filter(|f| f.iter().all(|x| x.is_finite())).unwrap_or([0.0, w]);
    let (a, b) = (a.min(b).clamp(0.0, w), a.max(b).clamp(0.0, w));
    // A frame that misses the layer altogether: its own edges.
    let (a, b) = if b - a < 1.0 { (0.0, w) } else { (a, b) };
    let y = if y.is_finite() { y } else { 0.0 };
    ([a, y], [b, y])
}

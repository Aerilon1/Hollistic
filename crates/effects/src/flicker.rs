//! Flicker (`ec.stylize.flicker`): one time signal drives many picture properties.
//!
//! A flicker is a time signal ([`crate::signal::sig`], continuous-time, so frame rates and render
//! order don't matter) applied at once to brightness, contrast, saturation, hue, per-channel
//! gain, blur, position jitter, opacity and an optional glow kick, each with its own amount and
//! lag. The targets share one signal (the "one light source" look); Decorrelate mixes in a
//! signal of each target's own (and of each colour channel, for colour flicker). Spatial
//! Variation lets the strength change across the frame; Dropouts turn whole frames black or
//! white. Audio-driven flicker is React to on Amount, not a parameter here.
//!
//! The steps (the GPU kernels `fl_*` in `effectcraft-gpu` `shaders/fx_sig_flicker.wgsl` do the
//! same arithmetic in the same order; this CPU render is their oracle):
//!
//! 1. **Per frame, on the CPU** ([`frame`]): every target's value from the signal, folded into a
//!    [`Frame`]: one 3 × 3 colour matrix (brightness × saturation × hue × gain, linear light),
//!    the contrast exponent, opacity, jitter, the blur's fractional pyramid level, the glow gain,
//!    the spatial noise's lattice and whether this frame is a dropout. Amount 0 = no frame: the
//!    buffer passes through untouched.
//! 2. **Blur** ([`blur_image`]): a mix of two adjacent pyramid levels ([`crate::pyramid`]) by the
//!    fractional level, so an animated blur grows smoothly instead of stepping.
//! 3. **Per pixel** ([`pixel`]): the source (and the blurred image) sampled at the jittered
//!    position (bilinear, transparent outside), decoded to straight linear light, contrast on
//!    luma (`Y' = 0.18 (Y / 0.18)^(1 + k)`, chromaticity kept), the matrix, mixed with the
//!    unflickered colour by the spatial weight `w` (1 when Uniform, value noise for Noise
//!    Regions, luma for Luminance-Weighted), opacity, encoded back. A dropout frame is exactly
//!    black or white (straight colour 0 or 1) at the flickered alpha.
//! 4. **Glow kick**: Radiant Glow's pyramid pass ([`crate::radiant_glow::kick_plan`]) on the
//!    result, adding `glow` × the highlights' light; skipped when the gain is 0.
//!
//! **Signals.** Each target `k` reads `mix(S(t − lag_k), S_k(t − lag_k), decorrelate)`, where `S`
//! is the shared signal and `S_k` the same settings with the target's own seed. Smooth Noise,
//! Random Hold and Periodic are bipolar (`2v − 1`, centred on no change); Burst and Strobe are
//! pulses (`v`, 0 = no change). Blur, glow, jitter size and opacity always use `v` (0..1).

use std::f64::consts::PI;

use effectcraft_keyframe::Value;
use effectcraft_raster::{Image, Px};

use crate::pyramid::{self, bilerp, level_sizes, ratio};
use crate::radiant_glow::{self as rg, EPS_A};
use crate::signal::{self, SignalMode, SignalParams, Wave};
use crate::util::gen_image;
use crate::{Buf, EffectCtx, EffectSpec, Params, num, on_beat, p, popup, slider};

pub const ID: &str = "ec.stylize.flicker";
/// The Phase From parameter's id ([`on_beat`]).
pub const PHASE_FROM: &str = "phaseFrom";

// Popups: append-only from the first release (`flicker_popups_are_append_only`).
pub const MODES: [&str; 5] = ["Smooth Noise", "Random Hold", "Burst", "Periodic", "Strobe"];
pub const VARIATIONS: [&str; 3] = ["Uniform", "Noise Regions", "Luminance-Weighted"];
pub const DROPOUT_COLORS: [&str; 2] = ["Black", "White"];

/// Spatial Variation modes ([`Frame::variation`]).
pub const VARIATION_UNIFORM: u32 = 0;
pub const VARIATION_NOISE: u32 = 1;
pub const VARIATION_LUMA: u32 = 2;

/// [`Frame::dropout`].
pub const DROPOUT_NONE: u32 = 0;
pub const DROPOUT_BLACK: u32 = 1;
pub const DROPOUT_WHITE: u32 = 2;

/// Rec. 709 luma weights (contrast, saturation, hue and Luminance-Weighted).
const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];
/// Contrast pivots on mid grey (linear).
pub const PIVOT: f32 = 0.18;
/// Below this luma contrast leaves a pixel alone.
pub const MIN_LUMA: f32 = 1e-6;
/// The smallest glow gain worth a pyramid pass.
pub const MIN_GLOW: f32 = 1e-6;

/// The signal streams (seed offsets): 0 is the shared signal.
const SHARED: u64 = 0;
// 5 was the RGB gain's: its channels read streams 10..=12 instead.
const T_BRIGHTNESS: u64 = 1;
const T_CONTRAST: u64 = 2;
const T_SATURATION: u64 = 3;
const T_HUE: u64 = 4;
const T_BLUR: u64 = 6;
const T_GLOW: u64 = 7;
const T_JITTER: u64 = 8;
const T_OPACITY: u64 = 9;
const CH_RED: u64 = 10;
const JITTER_X: u64 = 13;
const JITTER_Y: u64 = 14;
const DROPOUT: u64 = 15;
const REGIONS: u64 = 16;
const PERIOD_AMPLITUDE: u64 = 17;

pub fn specs() -> Vec<EffectSpec> {
    let lag = |id: &'static str, name: &'static str| p(id, name, num(0.0), slider(-10.0, 10.0, -1.0, 1.0, 3));
    vec![EffectSpec {
        id: ID,
        name: "Flicker",
        category: "Stylize",
        params: vec![
            p("amount", "Amount", num(100.0), slider(0.0, 100.0, 0.0, 100.0, 1)),
            p("mode", "Mode", Value::Enum(0), popup(&MODES)),
            p("rate", "Rate (Hz)", num(8.0), slider(0.0, 240.0, 0.0, 30.0, 2)),
            p("smoothness", "Smoothness", num(75.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("randomness", "Randomness", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("seed", "Seed", num(0.0), slider(0.0, 1_000_000.0, 0.0, 1000.0, 0)),
            // The hits on the comp's markers, and the rate counted from the clip's
            // in point (new instances; saved ones read Layer Start, `migrate::legacy_default`).
            p("trigger", "Trigger", Value::Enum(0), popup(&on_beat::FLICKER_TRIGGERS)),
            p(PHASE_FROM, on_beat::PHASE_NAME, Value::Enum(on_beat::PHASE_IN_POINT), popup(&on_beat::PHASE_FROM)),
            p("targets/brightness", "Brightness (stops)", num(0.5), slider(-8.0, 8.0, -2.0, 2.0, 2)),
            lag("targets/brightnessLag", "Brightness Lag (s)"),
            p("targets/contrast", "Contrast", num(0.0), slider(-100.0, 100.0, -100.0, 100.0, 0)),
            lag("targets/contrastLag", "Contrast Lag (s)"),
            p("targets/saturation", "Saturation", num(0.0), slider(-100.0, 100.0, -100.0, 100.0, 0)),
            lag("targets/saturationLag", "Saturation Lag (s)"),
            p("targets/hue", "Hue (°)", num(0.0), slider(-180.0, 180.0, -45.0, 45.0, 1)),
            lag("targets/hueLag", "Hue Lag (s)"),
            p("targets/rgbGain", "RGB Gain", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            lag("targets/rgbGainLag", "RGB Gain Lag (s)"),
            p("targets/decorrelate", "Decorrelate", num(50.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            p("targets/blur", "Blur (px)", num(0.0), slider(0.0, 1000.0, 0.0, 50.0, 1)),
            lag("targets/blurLag", "Blur Lag (s)"),
            p("targets/glowKick", "Glow Kick", num(0.0), slider(0.0, 10.0, 0.0, 2.0, 2)),
            lag("targets/glowKickLag", "Glow Kick Lag (s)"),
            p("targets/jitter", "Jitter (px)", num(0.0), slider(0.0, 500.0, 0.0, 10.0, 2)),
            lag("targets/jitterLag", "Jitter Lag (s)"),
            p("targets/opacity", "Opacity", num(0.0), slider(0.0, 100.0, 0.0, 100.0, 0)),
            lag("targets/opacityLag", "Opacity Lag (s)"),
            p("spatial/variation", "Variation", Value::Enum(0), popup(&VARIATIONS)),
            p("spatial/regionScale", "Region Scale (px)", num(200.0), slider(1.0, 10_000.0, 10.0, 1000.0, 0)),
            p("spatial/regionSpeed", "Region Speed", num(0.5), slider(0.0, 100.0, 0.0, 5.0, 2)),
            p("dropouts/probability", "Probability", num(0.0), slider(0.0, 100.0, 0.0, 20.0, 1)),
            p("dropouts/color", "Color", Value::Enum(0), popup(&DROPOUT_COLORS)),
            p("dropouts/length", "Length (frames)", num(1.0), slider(1.0, 1000.0, 1.0, 10.0, 0)),
        ],
        render,
        gpu: true,
        float: true,
    }]
}

/// Effect Controls hides the controls that do nothing with the current values
/// (`catalog::param_shown`): a target's Lag while the target is 0, Region Scale / Speed unless
/// Variation is Noise Regions, the dropouts' Color / Length while Probability is 0. `f` reads a
/// number, `e` a popup.
pub fn shown(param: &str, e: &dyn Fn(&str) -> u32, f: &dyn Fn(&str) -> f64) -> bool {
    if let Some(target) = param.strip_suffix("Lag").filter(|t| t.starts_with("targets/")) {
        return f(target) != 0.0;
    }
    match param {
        "spatial/regionScale" | "spatial/regionSpeed" => e("spatial/variation") == VARIATION_REGIONS,
        "dropouts/color" | "dropouts/length" => f("dropouts/probability") > 0.0,
        // The markers set the hits' times: no phase to count from.
        PHASE_FROM => e("trigger") != on_beat::FLICKER_TRIGGER_MARKERS,
        _ => true,
    }
}

/// Variation ▸ Noise Regions ([`VARIATIONS`]).
const VARIATION_REGIONS: u32 = 1;

// ---------------------------------------------------------------- signals

/// The seed of stream `k` of an instance seed (`seed ⊕ k`, spread so neighbouring streams
/// don't share hash inputs).
fn stream(seed: u64, k: u64) -> u64 {
    seed ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// The flicker's signal settings (Mode, Rate, Smoothness, Randomness) and seed.
#[derive(Clone, Copy, Debug)]
pub struct Signal<'a> {
    pub p: SignalParams,
    pub seed: u64,
    /// Periodic: each cycle's amplitude is `1 − randomness · random` (0..1).
    pub randomness: f64,
    /// Smooth Noise, Random Hold and Periodic swing both ways.
    pub bipolar: bool,
    /// Trigger ▸ Sequence Markers: the hits' layer times (sorted); every stream
    /// reads the pulse at them ([`on_beat::marker_pulse`]). `None`: Trigger ▸ Rate.
    pub marks: Option<&'a [f64]>,
}

impl<'a> Signal<'a> {
    /// The signal firing on sorted `marks` (Trigger ▸ Sequence Markers): pulses,
    /// so it never swings both ways.
    pub fn with_marks(self, marks: &'a [f64]) -> Signal<'a> {
        Signal { marks: Some(marks), bipolar: false, ..self }
    }

    pub fn new(pr: &Params, instance: u32) -> Signal<'static> {
        let rate = pr.f("rate");
        let rate = if rate.is_finite() { rate.max(0.0) } else { 0.0 };
        let smooth = (pr.f("smoothness") / 100.0).clamp(0.0, 1.0);
        let r = (pr.f("randomness") / 100.0).clamp(0.0, 1.0);
        let r = if r.is_finite() { r } else { 0.0 };
        let mode = match pr.e("mode") {
            1 => SignalMode::RandomHold,
            2 => SignalMode::Burst,
            3 => SignalMode::Periodic(Wave::Sine),
            4 => SignalMode::Strobe,
            _ => SignalMode::Smooth,
        };
        let cell = if rate > 0.0 { 1.0 / rate } else { 0.0 };
        let p = SignalParams {
            mode,
            frequency: rate,
            smoothness: smooth,
            octaves: 4,
            roughness: 0.75 * r,
            probability: 1.0 - 0.9 * r,
            attack: 0.25 * smooth * cell,
            decay: smooth * cell,
            ..Default::default()
        };
        let bipolar = matches!(mode, SignalMode::Smooth | SignalMode::RandomHold | SignalMode::Periodic(_));
        Signal { p, seed: signal::seed(pr.f("seed"), instance), randomness: r, bipolar, marks: None }
    }

    /// Stream `k` at `t` seconds, 0..1.
    pub fn v(&self, k: u64, t: f64) -> f64 {
        if let Some(marks) = self.marks {
            // Sequence Markers: one hit per marker, the same on every stream.
            let cell = if self.p.frequency > 0.0 { 1.0 / self.p.frequency } else { 0.0 };
            return on_beat::marker_pulse(marks, t, cell, self.p.attack, self.p.decay, matches!(self.p.mode, SignalMode::Strobe));
        }
        let s = stream(self.seed, k);
        let v = f64::from(signal::sig(s, t, &self.p));
        if matches!(self.p.mode, SignalMode::Periodic(_)) && self.randomness > 0.0 {
            let hold = SignalParams { mode: SignalMode::RandomHold, frequency: self.p.frequency, smoothness: 0.0, ..Default::default() };
            let h = f64::from(signal::sig(stream(s, PERIOD_AMPLITUDE), t, &hold));
            return v * (1.0 - self.randomness * h);
        }
        v
    }

    /// Smooth noise at Rate on stream `k` (0..1), whatever the mode: the jitter's direction (a
    /// Periodic wave would move X and Y together).
    pub fn noise(&self, k: u64, t: f64) -> f64 {
        let p = SignalParams { mode: SignalMode::Smooth, ..self.p };
        f64::from(signal::sig(stream(self.seed, k), t, &p))
    }

    /// Target `k`'s signal at `t` (0..1): the shared one mixed with its own by `decorrelate`.
    pub fn target(&self, k: u64, t: f64, decorrelate: f64) -> f64 {
        let shared = self.v(SHARED, t);
        if decorrelate <= 0.0 {
            return shared;
        }
        shared + (self.v(k, t) - shared) * decorrelate
    }

    /// `v` as a change: `2v − 1` for the bipolar modes, `v` for the pulses.
    pub fn signed(&self, v: f64) -> f64 {
        if self.bipolar { 2.0 * v - 1.0 } else { v }
    }
}

// ---------------------------------------------------------------- the frame (shared with the GPU)

/// Everything the CPU render and the GPU kernels share for one frame (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// Transfer curve of the buffer ([`rg::curve`]).
    pub curve: u32,
    /// The colour matrix (rows), straight linear light.
    pub m: [[f32; 3]; 3],
    /// Contrast exponent `k` (0 = off).
    pub contrast: f32,
    /// Opacity reduction, 0..1.
    pub opacity: f32,
    /// Position offset in buffer pixels (the content moves by it).
    pub jitter: [f32; 2],
    /// The blur's fractional pyramid level `log2(1 + radius)` (0 = off).
    pub blur: f32,
    /// The glow kick's gain (0 = no glow pass).
    pub glow: f32,
    /// Spatial Variation ([`VARIATION_UNIFORM`], [`VARIATION_NOISE`], [`VARIATION_LUMA`]).
    pub variation: u32,
    /// Noise Regions: hash seed, time lattice cell and position inside it.
    pub noise_seed: u32,
    pub zi: i32,
    pub zf: f32,
    /// Buffer → noise coordinates: `(x + ½ − origin) · inv`.
    pub origin: [f32; 2],
    pub inv: f32,
    /// [`DROPOUT_NONE`], [`DROPOUT_BLACK`] or [`DROPOUT_WHITE`].
    pub dropout: u32,
}

/// Whether the frame at layer time `t` (comp rate `fps`) is a dropout: Burst cells of Length
/// frames, each one a dropout with Probability × Amount, read half a frame in (so a frame never
/// sits on a cell edge).
pub fn dropout_at(sig: &Signal, pr: &Params, t: f64, fps: f64) -> bool {
    let amount = (pr.f("amount") / 100.0).clamp(0.0, 1.0);
    let prob = (pr.f("dropouts/probability") / 100.0).clamp(0.0, 1.0) * amount;
    if prob.is_nan() || prob <= 0.0 || fps.is_nan() || fps <= 0.0 || !t.is_finite() {
        return false;
    }
    let len = pr.f("dropouts/length");
    let len = if len.is_finite() { len.max(1.0) } else { 1.0 };
    let p = SignalParams { mode: SignalMode::Burst, frequency: fps / len, probability: prob, attack: 0.0, decay: 0.0, ..Default::default() };
    signal::sig(stream(sig.seed, DROPOUT), t + 0.5 / fps, &p) > 0.5
}

/// `a · b` of two 3 × 3 matrices (f64).
fn mul(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

/// Saturation `f` (1 = unchanged): `Y + (rgb − Y) · f`.
fn saturation_matrix(f: f64) -> [[f64; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| (1.0 - f) * LUMA[c] + if r == c { f } else { 0.0 }))
}

/// A hue rotation by `deg` that keeps Rec. 709 luma: the chroma pair (B − Y, R − Y) turns, green
/// follows from the luma.
pub fn hue_matrix(deg: f64) -> [[f64; 3]; 3] {
    let (s, c) = (deg * PI / 180.0).sin_cos();
    let apply = |v: [f64; 3]| -> [f64; 3] {
        let y = LUMA[0] * v[0] + LUMA[1] * v[1] + LUMA[2] * v[2];
        let (cb, cr) = (v[2] - y, v[0] - y);
        let (cb2, cr2) = (cb * c - cr * s, cb * s + cr * c);
        let (r, b) = (y + cr2, y + cb2);
        [r, (y - LUMA[0] * r - LUMA[2] * b) / LUMA[1], b]
    };
    let cols = [apply([1.0, 0.0, 0.0]), apply([0.0, 1.0, 0.0]), apply([0.0, 0.0, 1.0])];
    std::array::from_fn(|r| std::array::from_fn(|c| cols[c][r]))
}

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The frame for a buffer at `scale` with layer origin at `offset` (buffer pixels); `None` when
/// Amount is 0 (the buffer passes through untouched).
pub fn frame(ctx: &EffectCtx, scale: f64, offset: [f64; 2]) -> Option<Frame> {
    // Trigger ▸ Sequence Markers fires on the comp's markers (layer times); Rate
    // counts from Phase From's origin (the clip's in point, or layer time 0).
    let pr = ctx.params;
    let sig = Signal::new(pr, ctx.seed);
    if pr.e("trigger") == on_beat::FLICKER_TRIGGER_MARKERS {
        let marks = on_beat::markers(ctx);
        return frame_signal(pr, sig.with_marks(&marks), ctx.time, ctx.fps(), rg::curve(ctx), scale, offset);
    }
    let t = ctx.time - on_beat::phase_origin(ctx, pr.e(PHASE_FROM));
    frame_signal(pr, sig, t, ctx.fps(), rg::curve(ctx), scale, offset)
}

/// [`frame`] from its inputs: parameters, instance seed, layer time, comp rate, transfer curve.
pub fn frame_from(pr: &Params, instance: u32, t: f64, fps: f64, curve: u32, scale: f64, offset: [f64; 2]) -> Option<Frame> {
    frame_signal(pr, Signal::new(pr, instance), t, fps, curve, scale, offset)
}

/// [`frame_from`] with its [`Signal`] made (one that fires on markers, too), at
/// signal time `t` (the layer time less Phase From's origin).
pub fn frame_signal(pr: &Params, sig: Signal, t: f64, fps: f64, curve: u32, scale: f64, offset: [f64; 2]) -> Option<Frame> {
    let amount = (pr.f("amount") / 100.0).clamp(0.0, 1.0);
    if amount.is_nan() || amount <= 0.0 {
        return None;
    }
    let d = (pr.f("targets/decorrelate") / 100.0).clamp(0.0, 1.0);
    let d = if d.is_finite() { d } else { 0.0 };
    let fin = |v: f64| if v.is_finite() { v } else { 0.0 };
    let scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    // Target `k`'s amount (× Amount) and its signal at `t − lag`; nothing evaluated when 0.
    let target = |name: &str| -> Option<(f64, f64)> {
        let a = fin(pr.f(&format!("targets/{name}"))) * amount;
        if a == 0.0 {
            return None;
        }
        let tk = t - fin(pr.f(&format!("targets/{name}Lag")));
        Some((a, tk))
    };

    let mut m = IDENTITY;
    if let Some((a, tk)) = target("brightness") {
        let stops = (a * sig.signed(sig.target(T_BRIGHTNESS, tk, d))).clamp(-40.0, 40.0);
        m = [[stops.exp2(), 0.0, 0.0], [0.0, stops.exp2(), 0.0], [0.0, 0.0, stops.exp2()]];
    }
    if let Some((a, tk)) = target("saturation") {
        let f = (1.0 + a / 100.0 * sig.signed(sig.target(T_SATURATION, tk, d))).max(0.0);
        m = mul(&saturation_matrix(f), &m);
    }
    if let Some((a, tk)) = target("hue") {
        m = mul(&hue_matrix(a * sig.signed(sig.target(T_HUE, tk, d))), &m);
    }
    if let Some((a, tk)) = target("rgbGain") {
        let shared = sig.v(SHARED, tk);
        let g: [f64; 3] = std::array::from_fn(|c| {
            let own = sig.v(CH_RED + c as u64, tk);
            (1.0 + a / 100.0 * sig.signed(shared + (own - shared) * d)).max(0.0)
        });
        m = mul(&[[g[0], 0.0, 0.0], [0.0, g[1], 0.0], [0.0, 0.0, g[2]]], &m);
    }
    let contrast = target("contrast").map_or(0.0, |(a, tk)| (a / 100.0 * sig.signed(sig.target(T_CONTRAST, tk, d))).max(-1.0));
    let opacity = target("opacity").map_or(0.0, |(a, tk)| (a / 100.0 * sig.target(T_OPACITY, tk, d)).clamp(0.0, 1.0));
    let blur = target("blur").map_or(0.0, |(a, tk)| (1.0 + (a * sig.target(T_BLUR, tk, d)).max(0.0) * scale).log2());
    let glow = target("glowKick").map_or(0.0, |(a, tk)| (a * sig.target(T_GLOW, tk, d)).max(0.0));
    let jitter = target("jitter").map_or([0.0; 2], |(a, tk)| {
        let size = a.max(0.0) * sig.target(T_JITTER, tk, d) * scale;
        [size * (2.0 * sig.noise(JITTER_X, tk) - 1.0), size * (2.0 * sig.noise(JITTER_Y, tk) - 1.0)]
    });

    let variation = pr.e("spatial/variation").min(VARIATION_LUMA);
    let region = fin(pr.f("spatial/regionScale")).max(1.0);
    let z = fin(t * fin(pr.f("spatial/regionSpeed")).max(0.0));
    let zfloor = z.floor();
    let rs = stream(sig.seed, REGIONS);
    let dropout = if dropout_at(&sig, pr, t, fps) { 1 + pr.e("dropouts/color").min(1) } else { DROPOUT_NONE };
    let f32c = |v: f64| if v.is_finite() { v as f32 } else { 0.0 };
    Some(Frame {
        curve,
        m: std::array::from_fn(|r| std::array::from_fn(|c| f32c(m[r][c]))),
        contrast: f32c(contrast),
        opacity: f32c(opacity),
        jitter: [f32c(jitter[0]), f32c(jitter[1])],
        blur: f32c(blur),
        glow: if glow.is_finite() && glow as f32 >= MIN_GLOW { glow as f32 } else { 0.0 },
        variation,
        noise_seed: (rs ^ (rs >> 32)) as u32,
        zi: zfloor as i64 as i32,
        zf: (z - zfloor) as f32,
        origin: [f32c(offset[0]), f32c(offset[1])],
        inv: f32c(1.0 / (scale * region)),
        dropout,
    })
}

impl Frame {
    /// Whether the jitter moves the picture (bilinear sampling) or not (plain loads).
    pub fn jittered(&self) -> bool {
        self.jitter != [0.0, 0.0]
    }
    pub fn has_contrast(&self) -> bool {
        self.contrast != 0.0
    }
}

/// The two pyramid levels the blur mixes and the fraction between them for a `w` × `h` buffer
/// (level 0 = the buffer itself); `None` without blur.
pub fn blur_levels(blur: f32, w: u32, h: u32) -> Option<(usize, f32)> {
    let available = level_sizes(w, h, pyramid::MAX_LEVELS).len();
    if blur.is_nan() || blur <= 0.0 || available == 0 {
        return None;
    }
    let l = blur.min(available as f32);
    let l0 = (l.floor() as usize).min(available - 1);
    Some((l0, l - l0 as f32))
}

// ---------------------------------------------------------------- per-pixel steps

/// `Image::sample_bilinear` in `f32` (`sample_bilinear` in `common.wgsl`): pixel centres at
/// +0.5, transparent outside.
pub fn sample(img: &Image, x: f32, y: f32) -> Px {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (xi, yi) = (x0 as i64, y0 as i64);
    let a = img.get(xi, yi);
    let b = img.get(xi.saturating_add(1), yi);
    let c = img.get(xi, yi.saturating_add(1));
    let d = img.get(xi.saturating_add(1), yi.saturating_add(1));
    std::array::from_fn(|i| {
        let top = a[i] + (b[i] - a[i]) * tx;
        let bot = c[i] + (d[i] - c[i]) * tx;
        top + (bot - top) * ty
    })
}

/// The blur image: level `l0` (0 = `src`) and level `l0 + 1` sampled at every pixel centre and
/// mixed by `f` (`fl_blur`).
pub fn blur_image(src: &Image, l0: usize, f: f32) -> Image {
    let levels = pyramid::down(src, l0 + 1, false, None);
    let lo = if l0 == 0 { Some(src) } else { levels.get(l0 - 1) };
    let (Some(lo), Some(hi)) = (lo, levels.get(l0)) else { return src.clone() };
    let (w, h) = (src.width, src.height);
    let (ax, ay, bx, by) = (ratio(lo.width, w), ratio(lo.height, h), ratio(hi.width, w), ratio(hi.height, h));
    gen_image(w, h, |x, y| {
        let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
        let a = bilerp(lo, cx * ax, cy * ay);
        let b = bilerp(hi, cx * bx, cy * by);
        std::array::from_fn(|i| a[i] + (b[i] - a[i]) * f)
    })
}

/// lowbias32 (`fl_hash`).
pub fn hash32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

/// The lattice value at (ix, iy, iz), 0..1 (`fl_corner`).
fn corner(seed: u32, ix: i32, iy: i32, iz: i32) -> f32 {
    let h = hash32(ix as u32 ^ hash32(iy as u32 ^ hash32(iz as u32 ^ seed)));
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

/// 6t⁵ − 15t⁴ + 10t³ (`fl_fade`).
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// Noise Regions: 3-D value noise at (nx, ny) and the frame's time cell (`fl_noise`), 0..1.
pub fn region_noise(fr: &Frame, nx: f32, ny: f32) -> f32 {
    let x0 = nx.floor();
    let y0 = ny.floor();
    let (ix, iy, iz) = (x0 as i32, y0 as i32, fr.zi);
    let ux = fade(nx - x0);
    let uy = fade(ny - y0);
    let uz = fade(fr.zf);
    let (ix1, iy1, iz1) = (ix.wrapping_add(1), iy.wrapping_add(1), iz.wrapping_add(1));
    let s = fr.noise_seed;
    let c000 = corner(s, ix, iy, iz);
    let c100 = corner(s, ix1, iy, iz);
    let c010 = corner(s, ix, iy1, iz);
    let c110 = corner(s, ix1, iy1, iz);
    let c001 = corner(s, ix, iy, iz1);
    let c101 = corner(s, ix1, iy, iz1);
    let c011 = corner(s, ix, iy1, iz1);
    let c111 = corner(s, ix1, iy1, iz1);
    let x00 = c000 + (c100 - c000) * ux;
    let x10 = c010 + (c110 - c010) * ux;
    let x01 = c001 + (c101 - c001) * ux;
    let x11 = c011 + (c111 - c011) * ux;
    let y0v = x00 + (x10 - x00) * uy;
    let y1v = x01 + (x11 - x01) * uy;
    y0v + (y1v - y0v) * uz
}

/// Rec. 709 luma, unclamped (`fl_luma`).
fn luma(s: [f32; 3]) -> f32 {
    0.2126 * s[0] + 0.7152 * s[1] + 0.0722 * s[2]
}

/// Straight linear colour of premultiplied working-space pixel `c` (0 where transparent).
fn straight(curve: u32, c: Px) -> [f32; 3] {
    let l = rg::lin(curve, c);
    let a = c[3];
    if a > EPS_A { [l[0] / a, l[1] / a, l[2] / a] } else { [0.0; 3] }
}

/// The spatial weight of output pixel (x, y) with the unflickered sample `sharp` (`fl_weight`).
fn weight(fr: &Frame, sharp: Px, x: usize, y: usize) -> f32 {
    match fr.variation {
        VARIATION_NOISE => region_noise(fr, (x as f32 + 0.5 - fr.origin[0]) * fr.inv, (y as f32 + 0.5 - fr.origin[1]) * fr.inv),
        VARIATION_LUMA => luma(straight(fr.curve, sharp)).clamp(0.0, 1.0),
        _ => 1.0,
    }
}

/// `img` at output pixel (x, y): moved by the jitter (bilinear) or loaded as is (`fl_load`).
fn load(fr: &Frame, img: &Image, x: usize, y: usize) -> Px {
    if fr.jittered() {
        return sample(img, x as f32 + 0.5 - fr.jitter[0], y as f32 + 0.5 - fr.jitter[1]);
    }
    img.get(x as i64, y as i64)
}

/// The output pixel (x, y) (`fl_main`): `src` is the buffer, `blurred` the [`blur_image`].
pub fn pixel(fr: &Frame, src: &Image, blurred: Option<&Image>, x: usize, y: usize) -> Px {
    let sharp = load(fr, src, x, y);
    let w = weight(fr, sharp, x, y);
    let c = match blurred {
        Some(b) => {
            let bl = load(fr, b, x, y);
            std::array::from_fn(|i| sharp[i] + (bl[i] - sharp[i]) * w)
        }
        None => sharp,
    };
    let a = c[3];
    let s = straight(fr.curve, c);
    let ao = a * (1.0 - fr.opacity * w);
    if fr.dropout != DROPOUT_NONE {
        let v = if fr.dropout == DROPOUT_WHITE { ao } else { 0.0 };
        return [v, v, v, ao];
    }
    let mut f = s;
    if fr.has_contrast() {
        let y = luma(s);
        if y > MIN_LUMA {
            let k = (fr.contrast * (y / PIVOT).log2()).exp2();
            f = [f[0] * k, f[1] * k, f[2] * k];
        }
    }
    let m = &fr.m;
    let f =
        [m[0][0] * f[0] + m[0][1] * f[1] + m[0][2] * f[2], m[1][0] * f[0] + m[1][1] * f[1] + m[1][2] * f[2], m[2][0] * f[0] + m[2][1] * f[1] + m[2][2] * f[2]];
    let o = [s[0] + (f[0] - s[0]) * w, s[1] + (f[1] - s[1]) * w, s[2] + (f[2] - s[2]) * w];
    if ao.is_nan() || ao <= EPS_A {
        return [0.0, 0.0, 0.0, ao.max(0.0)];
    }
    if fr.curve == 0 {
        return [o[0] * ao, o[1] * ao, o[2] * ao, ao];
    }
    [rg::encode(fr.curve, o[0]) * ao, rg::encode(fr.curve, o[1]) * ao, rg::encode(fr.curve, o[2]) * ao, ao]
}

// ---------------------------------------------------------------- the CPU render

fn render(ctx: &EffectCtx, mut b: Buf) -> Buf {
    if b.img.is_empty() {
        return b;
    }
    let Some(fr) = frame(ctx, b.scale, b.offset) else { return b };
    b.img = flicker_image(&fr, &b.img, b.scale);
    b
}

/// The flickered `src` (a buffer at `scale`): the GPU path's steps, on the CPU.
pub fn flicker_image(fr: &Frame, src: &Image, scale: f64) -> Image {
    let (w, h) = (src.width, src.height);
    let blurred = blur_levels(fr.blur, w, h).map(|(l0, f)| blur_image(src, l0, f));
    let out = gen_image(w, h, |x, y| pixel(fr, src, blurred.as_ref(), x, y));
    if fr.glow > 0.0 && fr.dropout == DROPOUT_NONE {
        let pl = rg::kick_plan(f64::from(fr.glow), fr.curve, scale, w, h);
        return rg::glow_image(&pl, &out, None);
    }
    out
}

#[cfg(test)]
#[path = "flicker_tests.rs"]
mod tests;

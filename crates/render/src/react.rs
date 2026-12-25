//! React to: a property follows the sound of
//! a footage layer, the brightness of a region of a layer, another property or the generated
//! signal, saved as one canonical expression.
//!
//! The canonical text is `// react\nreact(value, {…})` with the [`ReactSpec`] as JSON ([`write`]);
//! [`parse`] accepts exactly that shape (whitespace aside), anything else is a custom expression.
//! The expression runtime (`effectcraft-expr`, its `react` module and `prelude_custom.js`) asks the
//! resolver for the raw signal ([`raw`]; `luma` samples the layer there) and shapes it with
//! [`shape`]: everything but the JS call itself is here, so the engine's commands, Effect Controls'
//! sparkline and the runtime share one definition.
//!
//! Determinism: the raw signal is a pure function of the project, the footage and the comp time
//! (the audio feature cache's lookups and its fixed look-back smoothing; the signal generator's
//! `sig`; a property's value), so frames agree in any order and on any thread.

use serde::{Deserialize, Serialize};

use effectcraft_effects::audio_feat::{self, Feature, Layout, Smooth};
use effectcraft_effects::signal::{self, SignalMode, SignalParams, Wave};
use effectcraft_keyframe::Value;
use effectcraft_project::{Layer, PropGroup};
use effectcraft_time::Tick;

use crate::audio_feat_host;
use crate::eval::EvalCtx;

/// The first line of a canonical React to expression.
pub const TAG: &str = "// react";

/// The limits of React to on audio effects (the popover's footer and the command help).
pub const LIMITS: &str = "On an audio effect's parameter the value is evaluated every 512 samples (expressions), not per sample. Ducking music under dialogue is the Auto Duck effect.";

/// Why an audio source gives the static value: v1 reads footage layers with sound only (SG3).
pub const FOOTAGE_ONLY: &str = "Audio layer: a footage layer with sound (precomps, solids and other layers aren't supported yet)";

/// Why an audio source gives the static value in a panel before any render analysed it.
pub const NOT_ANALYSED: &str = "the sound isn't analysed yet (it is once the comp plays or renders)";

/// What a property reacts to and how (serde camelCase; the JSON of the canonical expression).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ReactSpec {
    pub src: Source,
    /// Scale of the shaped signal, one for every dimension or one per dimension.
    #[serde(default = "Amount::one")]
    pub amount: Amount,
    /// Maps the raw signal `in` → `out` (clamped) before Invert and Amount.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<Range>,
    /// Attack / release over the fixed look-back (audio and signal sources only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub smooth: Option<SmoothSpec>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub invert: bool,
    #[serde(default, skip_serializing_if = "MapMode::is_add")]
    pub map: MapMode,
}

/// The signal a property reacts to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum Source {
    /// The sound of a footage layer of the same comp.
    Audio(AudioSrc),
    /// The mean brightness (Rec. 709 luma × alpha) of a rect of a layer, after its effects.
    Luma(LumaSrc),
    /// Another property's value.
    Prop(PropSrc),
    /// The signature effects' generated signal.
    Signal(SignalSpec),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct AudioSrc {
    /// The source layer's name in the property's comp.
    pub layer: String,
    pub feature: AudioFeature,
    /// The Hz range of [`AudioFeature::Band`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub band: Option<[f64; 2]>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum AudioFeature {
    /// RMS relative to a full-scale sine's (× √2), 0…1.
    Level,
    /// The sample peak, 0…1.
    Peak,
    /// The band power over `band` Hz, 0…1 over −60…0 dB.
    Band,
    /// The onset strength, 0…1.
    Onset,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct LumaSrc {
    pub layer: String,
    /// `[left, top, width, height]` in the layer's own space; `None` = the whole layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rect: Option<[f64; 4]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct PropSrc {
    /// The layer's name; `None` = the reacting property's own layer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<String>,
    /// The property's path on that layer (`transform/opacity`, `@12`).
    pub path: String,
}

/// [`SignalParams`] as JSON, plus the seed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
pub struct SignalSpec {
    pub mode: SigMode,
    pub frequency: f64,
    pub smoothness: f64,
    pub octaves: u32,
    pub roughness: f64,
    pub bias: f64,
    pub min: f64,
    pub max: f64,
    pub probability: f64,
    pub attack: f64,
    pub decay: f64,
    pub seed: f64,
}

impl Default for SignalSpec {
    fn default() -> Self {
        let p = SignalParams::default();
        SignalSpec {
            mode: SigMode::Smooth,
            frequency: p.frequency,
            smoothness: p.smoothness,
            octaves: p.octaves,
            roughness: p.roughness,
            bias: p.bias,
            min: p.min,
            max: p.max,
            probability: p.probability,
            attack: p.attack,
            decay: p.decay,
            seed: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SigMode {
    #[default]
    Smooth,
    RandomHold,
    Burst,
    Sine,
    Square,
    Saw,
    Strobe,
}

impl SignalSpec {
    pub fn params(&self) -> SignalParams {
        let mode = match self.mode {
            SigMode::Smooth => SignalMode::Smooth,
            SigMode::RandomHold => SignalMode::RandomHold,
            SigMode::Burst => SignalMode::Burst,
            SigMode::Sine => SignalMode::Periodic(Wave::Sine),
            SigMode::Square => SignalMode::Periodic(Wave::Square),
            SigMode::Saw => SignalMode::Periodic(Wave::Saw),
            SigMode::Strobe => SignalMode::Strobe,
        };
        SignalParams {
            mode,
            frequency: self.frequency,
            smoothness: self.smoothness,
            octaves: self.octaves.clamp(1, 8),
            roughness: self.roughness,
            bias: self.bias,
            min: self.min,
            max: self.max,
            probability: self.probability,
            attack: self.attack,
            decay: self.decay,
        }
    }
    /// The seed [`signal::sig`] is called with.
    pub fn seed(&self) -> u64 {
        signal::seed(self.seed, 0)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Amount {
    One(f64),
    Per(Vec<f64>),
}

impl Amount {
    fn one() -> Amount {
        Amount::One(1.0)
    }
    /// The amount of dimension `i` (missing dimensions of a per-dimension amount: 0).
    pub fn at(&self, i: usize) -> f64 {
        match self {
            Amount::One(a) => *a,
            Amount::Per(v) => v.get(i).copied().unwrap_or(0.0),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Range {
    #[serde(rename = "in")]
    pub input: [f64; 2],
    pub out: [f64; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields, default)]
pub struct SmoothSpec {
    /// Rise time constant (s).
    pub attack: f64,
    /// Fall time constant (s).
    pub release: f64,
}

impl Default for SmoothSpec {
    fn default() -> Self {
        SmoothSpec { attack: 0.0, release: 0.0 }
    }
}

/// How the shaped signal `d = amount × s` combines with the property's static value `v`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MapMode {
    /// `v + d`.
    #[default]
    Add,
    /// `v × (1 + d / 100)`: amount in percent.
    Multiply,
    /// `d`.
    Replace,
}

impl MapMode {
    fn is_add(&self) -> bool {
        *self == MapMode::Add
    }
}

/// The canonical expression of `spec`.
pub fn write(spec: &ReactSpec) -> String {
    format!("{TAG}\nreact(value, {})", serde_json::to_string(spec).unwrap_or_else(|_| "null".into()))
}

/// The spec of a canonical React to expression; `None` for any other text.
pub fn parse(text: &str) -> Option<ReactSpec> {
    let rest = text.trim().strip_prefix(TAG)?;
    // The tag is the whole first line.
    let rest = rest.strip_prefix(['\r', '\n'])?.trim();
    let rest = rest.strip_suffix(';').unwrap_or(rest).trim_end();
    let inner = rest.strip_prefix("react")?.trim_start().strip_prefix('(')?.strip_suffix(')')?;
    let json = inner.trim_start().strip_prefix("value")?.trim_start().strip_prefix(',')?;
    serde_json::from_str(json).ok()
}

/// Whether `text` looks like a React to expression (`fork_compat`: upstream evaluates `react` as
/// undefined and falls back to the value).
pub fn looks_like(text: &str) -> bool {
    text.trim_start().starts_with(TAG) && text.contains("react(")
}

/// Whether any property of `layer` has a React to expression.
pub fn layer_reacts(layer: &Layer) -> bool {
    group_reacts(&layer.props)
}

fn group_reacts(g: &PropGroup) -> bool {
    let mut any = false;
    g.walk("", &mut |_, p| any |= p.expr.as_ref().is_some_and(|e| looks_like(&e.text)));
    any
}

/// Whether a property of this value kind can react (numbers, angles, points and colours).
pub fn supported(v: &Value) -> bool {
    matches!(v, Value::Scalar(_) | Value::Vec2(_) | Value::Vec3(_) | Value::Color(_))
}

/// Whether `prop` can react: a [`supported`] value that isn't a popup, checkbox,
/// layer, mask, path, text, file or hidden parameter (a mask popup stores a number).
pub fn can_react(prop: &effectcraft_project::Property) -> bool {
    use effectcraft_project::ParamUi as U;
    supported(&prop.value)
        && !matches!(prop.ui, U::Checkbox | U::Popup { .. } | U::Layer | U::Mask | U::Path | U::Text | U::File { .. } | U::Gradient | U::Hidden)
}

/// The dimensions an expression sees of `prop` (a 2D layer's Position, Scale and Anchor Point
/// have two; as `effectcraft_expr::host::prop_dims`).
pub fn dims(layer: &Layer, prop: &effectcraft_project::Property) -> usize {
    match &prop.value {
        Value::Vec3(_) if prop.shown_dims == 2 && !layer.is_3d() => 2,
        v => v.dims(),
    }
}

/// Checks `spec` for a property of `dims` dimensions (as expressions see it).
pub fn validate(spec: &ReactSpec, dims: usize) -> Result<(), String> {
    let finite = |xs: &[f64], what: &str| if xs.iter().all(|x| x.is_finite()) { Ok(()) } else { Err(format!("{what} must be finite numbers")) };
    match &spec.amount {
        Amount::One(a) => finite(&[*a], "amount")?,
        Amount::Per(v) => {
            finite(v, "amount")?;
            if v.len() != dims {
                return Err(format!("amount has {} values; the property has {dims} dimension(s)", v.len()));
            }
        }
    }
    if let Some(r) = &spec.range {
        finite(&[r.input[0], r.input[1], r.out[0], r.out[1]], "range")?;
    }
    if let Some(s) = &spec.smooth {
        finite(&[s.attack, s.release], "smooth")?;
        if s.attack < 0.0 || s.release < 0.0 {
            return Err("attack and release must be 0 or more".into());
        }
        if matches!(spec.src, Source::Luma(_) | Source::Prop(_)) {
            return Err("smoothing works on audio and signal sources only".into());
        }
    }
    match &spec.src {
        Source::Audio(a) => match (a.feature, a.band) {
            (AudioFeature::Band, None) => return Err("a band feature needs `band: [lo, hi]` (Hz)".into()),
            (AudioFeature::Band, Some([lo, hi])) => {
                finite(&[lo, hi], "band")?;
                if !(lo > 0.0 && lo < hi) {
                    return Err(format!("band must be lo < hi above 0 Hz, not [{lo}, {hi}]"));
                }
            }
            _ => {}
        },
        Source::Luma(l) => {
            if let Some(r) = l.rect {
                finite(&r, "rect")?;
                if r[2] <= 0.0 || r[3] <= 0.0 {
                    return Err("rect needs a positive width and height".into());
                }
            }
        }
        Source::Prop(p) => {
            if p.path.trim().is_empty() {
                return Err("a property source needs a `path`".into());
            }
        }
        Source::Signal(s) => {
            finite(&[s.frequency, s.smoothness, s.roughness, s.bias, s.min, s.max, s.probability, s.attack, s.decay, s.seed], "signal settings")?
        }
    }
    Ok(())
}

/// Shapes the raw signal (one value, or one per dimension) onto the static `value`: range in → out
/// (clamped), invert (within the out range, else `1 − s`), amount per dimension, then the map.
pub fn shape(spec: &ReactSpec, raw: &[f64], value: &[f64]) -> Vec<f64> {
    value
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let Some(&r) = raw.get(i).or_else(|| raw.last()) else { return v };
            let mut s = r;
            if let Some(rg) = &spec.range {
                let [a, b] = rg.input;
                let u = if b != a {
                    ((s - a) / (b - a)).clamp(0.0, 1.0)
                } else if s >= a {
                    1.0
                } else {
                    0.0
                };
                s = rg.out[0] + (rg.out[1] - rg.out[0]) * u;
            }
            if spec.invert {
                s = match &spec.range {
                    Some(rg) => rg.out[0] + rg.out[1] - s,
                    None => 1.0 - s,
                };
            }
            let d = spec.amount.at(i) * s;
            let out = match spec.map {
                MapMode::Add => v + d,
                MapMode::Multiply => v * (1.0 + d / 100.0),
                MapMode::Replace => d,
            };
            if out.is_finite() { out } else { v }
        })
        .collect()
}

/// The static value (per dimension) that puts a reacting property's
/// evaluated value on `target`, from what it shows now (`shown`) and its static value (`fixed`):
/// Add keeps the offset (`target − (shown − fixed)`), Multiply divides by the factor
/// (`shown / fixed`), Replace gives `target` (the static value doesn't move it). Where the factor
/// can't be read (a static 0, a factor 0): `target`. Exact in one step, so a drag that applies it
/// every frame never drifts.
pub fn static_for(map: MapMode, shown: &[f64], fixed: &[f64], target: &[f64]) -> Vec<f64> {
    target
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let (s, f) = (shown.get(i).copied().unwrap_or(0.0), fixed.get(i).copied().unwrap_or(0.0));
            let out = match map {
                MapMode::Add => t - (s - f),
                MapMode::Multiply => {
                    let k = s / f;
                    if f.abs() > 1e-12 && k.is_finite() && k.abs() > 1e-9 { t / k } else { t }
                }
                MapMode::Replace => t,
            };
            if out.is_finite() { out } else { t }
        })
        .collect()
}

/// The raw signal at comp time `t` (s) for a property of `own` in `ctx`'s comp: one value, or (a
/// property source) one per dimension. `Err`: why the property shows its static value. Luma
/// sources are sampled by the expression runtime (`Err` here).
pub fn raw(ctx: &EvalCtx, own: &Layer, spec: &ReactSpec, t: f64) -> Result<Vec<f64>, String> {
    match &spec.src {
        Source::Audio(a) => audio(ctx, a, spec.smooth, t).map(|v| vec![v]),
        Source::Signal(s) => {
            let (seed, p) = (s.seed(), s.params());
            let at = |x: f64| f64::from(signal::sig(seed, x, &p));
            Ok(vec![match spec.smooth {
                Some(sm) => follow(sm, t, at),
                None => at(t),
            }])
        }
        Source::Prop(p) => {
            let layer = match &p.layer {
                Some(name) => ctx.comp.layer_by_name(name).ok_or_else(|| format!("no layer named \"{name}\""))?,
                None => own,
            };
            let pr = layer.props.prop(&p.path).ok_or_else(|| format!("no property `{}` on \"{}\"", p.path, layer.name))?;
            let v = ctx.at(Tick::from_seconds_f64(t)).value(layer, pr);
            if !supported(&v) {
                return Err(format!("`{}` isn't a number, point or colour", p.path));
            }
            Ok(v.components())
        }
        Source::Luma(_) => Err("brightness is sampled by the expression engine".into()),
    }
}

/// Why `spec` gives the static value right now (`None`: it reacts). Luma sources: only whether
/// the layer exists.
pub fn why_static(ctx: &EvalCtx, own: &Layer, spec: &ReactSpec) -> Option<String> {
    match &spec.src {
        Source::Luma(l) => ctx.comp.layer_by_name(&l.layer).is_none().then(|| format!("no layer named \"{}\"", l.layer)),
        _ => raw(ctx, own, spec, ctx.time.seconds()).err(),
    }
}

/// Rec. 709 luma of a straight RGBA sample, times its alpha.
pub fn luma(rgba: [f32; 4]) -> f64 {
    let [r, g, b, a] = rgba.map(f64::from);
    (0.2126 * r + 0.7152 * g + 0.0722 * b) * a
}

fn audio(ctx: &EvalCtx, a: &AudioSrc, smooth: Option<SmoothSpec>, t: f64) -> Result<f64, String> {
    let layer = ctx.comp.layer_by_name(&a.layer).ok_or_else(|| format!("no layer named \"{}\"", a.layer))?;
    let src = audio_feat_host::audio_source_over(ctx, layer.id.0, [t, t]).ok_or(FOOTAGE_ONLY)?; // An expression remap is read around `t`
    // A sound the mixer doesn't play at `t` (before the layer's in point, from its
    // out point, a held stretch of its Time Remap) is quiet.
    if !src.plays_at(t) {
        return Ok(0.0);
    }
    let key = src.key(Layout::default());
    let fetch = audio_feat_host::fetch(ctx, layer);
    let st = src.source_time(t);
    let feature = match a.feature {
        AudioFeature::Level => Feature::Rms,
        AudioFeature::Peak => Feature::Peak,
        AudioFeature::Onset => Feature::Onset,
        AudioFeature::Band => {
            let [lo, hi] = a.band.ok_or("a band feature needs `band`")?;
            Feature::Bands { lo_hz: lo as f32, hi_hz: hi as f32 }
        }
    };
    let v = match smooth {
        // As heard: backwards along the source on a reversed layer.
        Some(s) => src.smoothed(audio_feat::cache(), Layout::default(), t, feature, Smooth { attack: s.attack, release: s.release, window: None }, &fetch),
        None => match feature {
            Feature::Bands { lo_hz, hi_hz } => audio_feat::band(&key, st, [lo_hz, hi_hz], &fetch),
            f => audio_feat::at(&key, st, &fetch).map(|fr| match f {
                Feature::Peak => fr.peak,
                Feature::Onset => fr.onset,
                _ => fr.rms,
            }),
        },
    };
    let v = f64::from(v.ok_or(NOT_ANALYSED)?);
    Ok(match a.feature {
        AudioFeature::Level => (v * std::f64::consts::SQRT_2).min(1.0),
        _ => v,
    })
}

/// An attack / release follower over `f` with a fixed look-back, stepped on the audio feature
/// cache's hop grid (absolute multiples of the hop), so time `t` never depends on what was asked
/// before (the same rule as `audio_feat::FeatCache::smoothed`).
fn follow(s: SmoothSpec, t: f64, f: impl Fn(f64) -> f64) -> f64 {
    let dt = Layout::default().hop_s();
    let window = (9.0 * s.attack.max(s.release).max(0.0)).min(2.0);
    let pos = t / dt;
    if !pos.is_finite() {
        return f(t);
    }
    let k0 = pos.floor() as i64;
    let frac = pos - k0 as f64;
    let span = (window / dt).ceil() as i64;
    let step = |y: f64, v: f64, dt: f64| {
        let tc = if v > y { s.attack } else { s.release };
        let c = if tc > 0.0 { 1.0 - (-dt / tc).exp() } else { 1.0 };
        y + (v - y) * c
    };
    let mut y = 0.0;
    for k in k0 - span..=k0 {
        y = step(y, f(k as f64 * dt), dt);
    }
    if frac > 1e-9 {
        y = step(y, f(t), frac * dt);
    }
    y
}

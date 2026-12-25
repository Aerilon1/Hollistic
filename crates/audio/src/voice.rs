//! Hollistic: Clean Up Voice (`audio.cleanUpVoice`): the recipe and everything about it that
//! needs no `Session`: the parameters, the effect values it writes, the noise-floor statistics
//! that pick the silence threshold, the quiet stretch that becomes the noise sample and the gain.
//!
//! The steps reuse what the editor already has: Remove Silence's cut engine and level envelope,
//! Noise Reduction's spectral gate (or Voice Isolation), the EQ's filters and the true-peak
//! Limiter, measured with the BS.1770-4 meter. The order is fixed (see [`ORDER`]):
//!
//! 1. **Silences** first: they are cut on the timeline (ordinary cuts), so every later step works
//!    on what is left. The threshold sits a margin above the clip's own noise floor, which is
//!    what makes it follow "the situation and the background noise".
//! 2. **Noise**, then 3. **EQ**: effects on each piece. Noise reduction goes first so the EQ's
//!    treble boost doesn't lift hiss into the gate's decision.
//! 4. **Loudness** last: measured after the cuts and after noise reduction and EQ (both change the
//!    loudness), applied as the Limiter's input gain so the ceiling holds whatever the gain.

use effectcraft_effects::audio_eq::{self, BAND_IDS, BandType, ENABLE, FREQUENCY, GAIN, Q, SLOPE, TYPE};
use effectcraft_keyframe::Value as KV;
use serde_json::{Value, json};

/// Every effect the recipe adds is named `"<TAG>: …"`, so it can be found, switched off for a
/// comparison and replaced when the recipe runs again.
pub const TAG: &str = "Clean Up Voice";
pub const NOISE_NAME: &str = "Clean Up Voice: Noise";
pub const EQ_NAME: &str = "Clean Up Voice: EQ";
pub const LOUDNESS_NAME: &str = "Clean Up Voice: Loudness";

/// The order the steps run in (what the dialog and the result say).
pub const ORDER: [&str; 4] = ["silences", "noise", "eq", "loudness"];

/// Window levels at or below this are digital silence (dBFS), never noise.
pub const DIGITAL_SILENCE_DB: f32 = -95.0;

/// The loudness targets the dialog offers (LUFS): YouTube and most streaming, podcasts, broadcast.
pub const TARGETS: [(f64, &str); 3] = [(-14.0, "YouTube"), (-16.0, "Podcast"), (-23.0, "Broadcast")];

/// The recommended recipe's values.
pub const DEFAULT_TARGET: f64 = -14.0;
/// The true-peak ceiling: −2 dBTP, a full dB under the −1 dBTP platforms ask for, because
/// AAC / MP3 / Opus encoding overshoots the peaks it is given (a −1.5 dBTP mix with boosted
/// treble measured −0.8 dBTP after an AAC export), and almost every export is lossy.
pub const DEFAULT_CEILING: f64 = -2.0;
pub const DEFAULT_STRENGTH: f64 = 50.0;
pub const DEFAULT_MIN_SILENCE: f64 = 0.6;
pub const DEFAULT_KEEP: f64 = 0.3;
pub const DEFAULT_ROLLOFF_HZ: f64 = 80.0;
pub const DEFAULT_BASS_DB: f64 = 3.0;
pub const DEFAULT_TREBLE_DB: f64 = 3.0;
/// Bass boost: a low shelf at this frequency; treble boost: a high shelf at this one.
pub const BASS_HZ: f64 = 150.0;
pub const TREBLE_HZ: f64 = 5000.0;
/// The low roll-off's slope (dB per octave): steep enough for rumble, gentle on a deep voice.
pub const ROLLOFF_SLOPE: u32 = 18;
/// The Limiter's input gain range (dB).
pub const MAX_GAIN_DB: f64 = 24.0;

/// How noise is reduced.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NoiseMode {
    Off,
    /// Noise Reduction with a profile learned from a quiet part (no model, no GPU).
    Learn,
    /// Voice Isolation (Fast), when its model is installed.
    Ai,
}

impl NoiseMode {
    pub fn id(self) -> &'static str {
        match self {
            NoiseMode::Off => "off",
            NoiseMode::Learn => "learn",
            NoiseMode::Ai => "ai",
        }
    }
}

/// What the recipe does. `None` / `Off` is an unticked box.
#[derive(Clone, Debug, PartialEq)]
pub struct Recipe {
    /// (target LUFS, true-peak ceiling dBTP).
    pub loudness: Option<(f64, f64)>,
    pub noise: NoiseMode,
    /// 0-100.
    pub strength: f64,
    /// The noise sample (comp seconds) chosen by the user; `None`: the quietest stretch.
    pub noise_sample: Option<(f64, f64)>,
    pub silence: bool,
    /// dBFS; `None`: chosen from the noise floor ([`suggested_threshold`]).
    pub threshold: Option<f64>,
    pub min_silence: f64,
    /// Seconds of each shortened pause that stay.
    pub keep: f64,
    pub rolloff: Option<f64>,
    pub bass: Option<f64>,
    pub treble: Option<f64>,
}

impl Recipe {
    /// The tester's whole recipe: −14 LUFS / −1 dBTP, noise learned from a quiet part, silences
    /// shortened to 0.3 s, low roll-off, bass and treble boost.
    pub fn recommended() -> Recipe {
        Recipe {
            loudness: Some((DEFAULT_TARGET, DEFAULT_CEILING)),
            noise: NoiseMode::Learn,
            strength: DEFAULT_STRENGTH,
            noise_sample: None,
            silence: true,
            threshold: None,
            min_silence: DEFAULT_MIN_SILENCE,
            keep: DEFAULT_KEEP,
            rolloff: Some(DEFAULT_ROLLOFF_HZ),
            bass: Some(DEFAULT_BASS_DB),
            treble: Some(DEFAULT_TREBLE_DB),
        }
    }

    /// Whether anything is ticked.
    pub fn any(&self) -> bool {
        self.loudness.is_some() || self.noise != NoiseMode::Off || self.silence || self.has_eq()
    }

    pub fn has_eq(&self) -> bool {
        self.rolloff.is_some() || self.bass.is_some() || self.treble.is_some()
    }

    /// The recipe of the command's parameters: the recommended one where a key is absent.
    /// Numbers out of range are clamped; a wrong type or an unknown choice is refused.
    pub fn from_json(p: &Value) -> Result<Recipe, String> {
        let d = Recipe::recommended();
        let flag = |k: &str, def: bool| -> Result<bool, String> {
            match p.get(k) {
                None | Some(Value::Null) => Ok(def),
                Some(Value::Bool(b)) => Ok(*b),
                Some(v) => Err(format!("`{k}`: true or false, not {v}")),
            }
        };
        let num = |k: &str| -> Result<Option<f64>, String> {
            match p.get(k) {
                None | Some(Value::Null) => Ok(None),
                Some(v) => v.as_f64().filter(|x| x.is_finite()).map(Some).ok_or_else(|| format!("`{k}`: a number, not {v}")),
            }
        };
        let target = num("target")?.unwrap_or(DEFAULT_TARGET).clamp(-40.0, -5.0);
        let ceiling = num("ceiling")?.unwrap_or(DEFAULT_CEILING).clamp(-12.0, 0.0);
        let noise = match p.get("noise") {
            None | Some(Value::Null) => d.noise,
            Some(Value::Bool(false)) => NoiseMode::Off,
            Some(Value::Bool(true)) => NoiseMode::Learn,
            Some(Value::String(s)) => match s.as_str() {
                "off" => NoiseMode::Off,
                "learn" => NoiseMode::Learn,
                "ai" => NoiseMode::Ai,
                x => return Err(format!("`noise`: off, learn or ai, not `{x}`")),
            },
            Some(v) => return Err(format!("`noise`: off, learn or ai, not {v}")),
        };
        let sample = match (num("noiseStart")?, num("noiseEnd")?) {
            (Some(a), Some(b)) if b > a && b - a >= 0.05 => Some((a.max(0.0), b.max(0.0))),
            (None, None) => None,
            _ => return Err("`noiseStart` / `noiseEnd`: both, in seconds, the end at least 0.05 s after the start".into()),
        };
        let keep = num("keep")?.unwrap_or(DEFAULT_KEEP).clamp(0.0, 2.0);
        let opt = |on: bool, v: Option<f64>, def: f64, lo: f64, hi: f64| on.then(|| v.unwrap_or(def).clamp(lo, hi));
        Ok(Recipe {
            loudness: flag("loudness", true)?.then_some((target, ceiling)),
            noise,
            strength: num("strength")?.unwrap_or(DEFAULT_STRENGTH).clamp(0.0, 100.0),
            noise_sample: sample,
            silence: flag("silence", true)?,
            threshold: num("threshold")?.map(|t| t.clamp(-80.0, -10.0)),
            // A pause shorter than what it would keep has nothing to cut.
            min_silence: num("minSilence")?.unwrap_or(DEFAULT_MIN_SILENCE).clamp(0.1, 10.0).max(keep + 0.05),
            keep,
            rolloff: opt(flag("rolloff", true)?, num("rolloffHz")?, DEFAULT_ROLLOFF_HZ, 40.0, 200.0),
            bass: opt(flag("bass", true)?, num("bassDb")?, DEFAULT_BASS_DB, 0.0, 12.0),
            treble: opt(flag("treble", true)?, num("trebleDb")?, DEFAULT_TREBLE_DB, 0.0, 12.0),
        })
    }

    /// The recipe as the command's parameters (the dialog's call and the result's echo).
    pub fn to_json(&self) -> Value {
        let mut v = json!({
            "loudness": self.loudness.is_some(),
            "noise": self.noise.id(),
            "strength": self.strength,
            "silence": self.silence,
            "minSilence": self.min_silence,
            "keep": self.keep,
            "rolloff": self.rolloff.is_some(),
            "bass": self.bass.is_some(),
            "treble": self.treble.is_some(),
        });
        if let Some((t, c)) = self.loudness {
            v["target"] = json!(t);
            v["ceiling"] = json!(c);
        }
        if let Some(t) = self.threshold {
            v["threshold"] = json!(t);
        }
        if let Some((a, b)) = self.noise_sample {
            v["noiseStart"] = json!(a);
            v["noiseEnd"] = json!(b);
        }
        for (k, x) in [("rolloffHz", self.rolloff), ("bassDb", self.bass), ("trebleDb", self.treble)] {
            if let Some(x) = x {
                v[k] = json!(x);
            }
        }
        v
    }
}

// ---------------------------------------------------------------- the effects' values

/// One EQ band: type, frequency (Hz), gain (dB), Q, slope (dB/oct, cuts only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Band {
    pub kind: BandType,
    pub freq: f64,
    pub gain: f64,
    pub q: f64,
    pub slope: u32,
}

/// The voice EQ's bands: the low roll-off (a Butterworth high-pass), the bass boost (a low shelf
/// at [`BASS_HZ`]) and the treble boost (a high shelf at [`TREBLE_HZ`]), each when ticked. The
/// shelves have Q 0.707 (no overshoot) and reach half their gain at their frequency.
pub fn eq_bands(r: &Recipe) -> Vec<Band> {
    let bw = std::f64::consts::FRAC_1_SQRT_2;
    let mut out = Vec::new();
    if let Some(hz) = r.rolloff {
        out.push(Band { kind: BandType::LowCut, freq: hz, gain: 0.0, q: bw, slope: ROLLOFF_SLOPE });
    }
    if let Some(db) = r.bass.filter(|d| *d > 0.0) {
        out.push(Band { kind: BandType::LowShelf, freq: BASS_HZ, gain: db, q: bw, slope: 12 });
    }
    if let Some(db) = r.treble.filter(|d| *d > 0.0) {
        out.push(Band { kind: BandType::HighShelf, freq: TREBLE_HZ, gain: db, q: bw, slope: 12 });
    }
    out
}

/// The EQ parameter values for `bands` (slots 1, 2, …; the others off), Output Gain 0, Auto Gain off.
pub fn eq_values(bands: &[Band]) -> Vec<(&'static str, KV)> {
    let mut out = Vec::new();
    for (k, ids) in BAND_IDS.iter().enumerate() {
        match bands.get(k) {
            Some(b) => {
                out.push((ids[ENABLE], KV::Bool(true)));
                out.push((ids[TYPE], KV::Enum(b.kind.index())));
                out.push((ids[FREQUENCY], KV::Scalar(b.freq)));
                out.push((ids[GAIN], KV::Scalar(b.gain)));
                out.push((ids[Q], KV::Scalar(b.q)));
                out.push((ids[SLOPE], KV::Enum(audio_eq::slope_index(b.slope))));
            }
            None => out.push((ids[ENABLE], KV::Bool(false))),
        }
    }
    out.push((audio_eq::OUTPUT_GAIN, KV::Scalar(0.0)));
    out.push((audio_eq::AUTO_GAIN, KV::Bool(false)));
    out
}

/// Noise Reduction's values for `strength` (0-100): the reduction grows to 30 dB, and the
/// frequency smoothing with it (wider smoothing is what keeps a deep gate from leaving isolated
/// "musical" tones); a 6 dB margin over the profile, 20 ms attack, 150 ms release.
pub fn noise_values(strength: f64) -> Vec<(&'static str, KV)> {
    let s = if strength.is_finite() { strength.clamp(0.0, 100.0) } else { DEFAULT_STRENGTH };
    vec![
        ("reduction", KV::Scalar((s * 0.3 * 10.0).round() / 10.0)),
        ("sensitivity", KV::Scalar(6.0)),
        ("smoothing", KV::Scalar((2.0 + s / 25.0).round())),
        ("attack", KV::Scalar(20.0)),
        ("release", KV::Scalar(150.0)),
        ("output", KV::Enum(0)),
    ]
}

/// Voice Isolation's values (AI path): Fast, the voice alone, `strength` as its amount.
pub fn isolation_values(strength: f64) -> Vec<(&'static str, KV)> {
    let s = if strength.is_finite() { strength.clamp(0.0, 100.0) } else { DEFAULT_STRENGTH };
    vec![("mode", KV::Enum(0)), ("output", KV::Enum(0)), ("amount", KV::Scalar(50.0 + s / 2.0))]
}

/// The Limiter's values: `gain` dB in, the true-peak `ceiling`, a 50 ms release.
pub fn limiter_values(gain: f64, ceiling: f64) -> Vec<(&'static str, KV)> {
    vec![("inputGain", KV::Scalar(clamp_gain(gain))), ("ceiling", KV::Scalar(ceiling.clamp(-24.0, 0.0))), ("release", KV::Scalar(50.0))]
}

/// A gain held to the Limiter's input range (NaN: 0).
pub fn clamp_gain(g: f64) -> f64 {
    if g.is_finite() { g.clamp(-MAX_GAIN_DB, MAX_GAIN_DB) } else { 0.0 }
}

// ---------------------------------------------------------------- levels

/// Where a recording's quiet and loud parts sit (dBFS of 10 ms windows).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Levels {
    /// The 10th percentile: the room / hiss between words.
    pub floor: f64,
    /// The 95th percentile: speech.
    pub speech: f64,
}

/// The levels of 10 ms window levels `db` (dBFS; NaN = not measured; digital silence ignored).
/// `None` with fewer than 20 usable windows.
pub fn levels(db: &[f32]) -> Option<Levels> {
    let mut v: Vec<f32> = db.iter().copied().filter(|x| x.is_finite() && *x > DIGITAL_SILENCE_DB).collect();
    if v.len() < 20 {
        return None;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| f64::from(v.get(((v.len() - 1) as f64 * q).round() as usize).copied().unwrap_or(DIGITAL_SILENCE_DB));
    Some(Levels { floor: at(0.10), speech: at(0.95) })
}

/// The silence threshold for `levels`: above the floor by 30 % of the distance to speech, at
/// least 6 dB and at most 15 dB, within −70 … −20 dBFS. Unknown levels: −45 dBFS.
pub fn suggested_threshold(levels: Option<Levels>) -> f64 {
    let Some(l) = levels else { return -45.0 };
    let margin = ((l.speech - l.floor) * 0.3).clamp(6.0, 15.0);
    (l.floor + margin).clamp(-70.0, -20.0).round()
}

/// Remove Silence's (pad before speech, pad after speech) that leave `keep` seconds of a pause:
/// a little more after a phrase than before the next one, as a speaker breathes.
pub fn keep_pads(keep: f64) -> (f64, f64) {
    let k = if keep.is_finite() { keep.clamp(0.0, 2.0) } else { DEFAULT_KEEP };
    (k * 0.4, k * 0.6)
}

/// The first of the quietest `n` consecutive windows of `db` (linear mean power), skipping any
/// run that holds digital silence or unmeasured windows (a profile of nothing learns nothing).
/// `None` when no such run exists.
pub fn quietest_run(db: &[f32], n: usize) -> Option<usize> {
    let n = n.max(1);
    if db.len() < n {
        return None;
    }
    let power = |x: f32| if x.is_finite() && x > DIGITAL_SILENCE_DB { 10f64.powf(f64::from(x) / 10.0) } else { f64::NAN };
    let p: Vec<f64> = db.iter().map(|x| power(*x)).collect();
    let (mut sum, mut bad) = (0.0f64, 0usize);
    let mut best: Option<(f64, usize)> = None;
    for (i, x) in p.iter().enumerate() {
        if x.is_nan() {
            bad += 1
        } else {
            sum += x
        }
        if i >= n {
            let old = p.get(i - n).copied().unwrap_or(f64::NAN);
            if old.is_nan() { bad = bad.saturating_sub(1) } else { sum -= old }
        }
        if i + 1 >= n && bad == 0 && best.is_none_or(|(b, _)| sum < b - 1e-18) {
            best = Some((sum, i + 1 - n));
        }
    }
    best.map(|(_, s)| s)
}

/// The total length of `ranges` (seconds).
pub fn total(ranges: &[(f64, f64)]) -> f64 {
    ranges.iter().map(|(a, b)| (b - a).max(0.0)).sum()
}

#[cfg(test)]
#[path = "voice_tests.rs"]
mod tests;

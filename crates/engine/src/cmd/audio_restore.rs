//! The audio restoration helpers:
//! `audio.noiseProfile` (Noise Reduction's Get Noise Profile) and `audio.detectHum` (Hum Removal's
//! Detect). Both read the layer's audio before the effect with
//! [`effectcraft_render::audio::layer_audio_until`] (the mixdown's own code) and leave the analysis
//! to `effectcraft_effects::audio_restore`; this file holds only the specs, the parsing and the edit.

use effectcraft_effects::audio_restore as ar;
use effectcraft_project::{ItemId, LayerId};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use super::{CommandSpec, bad, f_p, has_comp, layer_p};
use crate::{EngineError, Result, Session, cmd};

pub const NOISE_PROFILE: &str = "audio.noiseProfile";
pub const DETECT_HUM: &str = "audio.detectHum";

/// The rate the analyses read at.
const ANALYSIS_RATE: u32 = 48_000;
/// The longest stretch `audio.noiseProfile` searches for its quiet half second (seconds).
const PROFILE_SEARCH_SECONDS: f64 = 120.0;
/// `audio.detectHum` listens to this much of the layer (seconds).
const HUM_SECONDS: f64 = 10.0;

/// Effect `id` (display name `name`) on layer `lid` of comp `cid` for command `cmd`: the one
/// `p.effect` names (its uid), else the layer's first; its uid and its place in the audio chain.
fn target(s: &Session, cid: ItemId, lid: LayerId, p: &Value, id: &str, name: &str, cmd: &str) -> Result<(u64, usize)> {
    let want = match p.get("effect") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| bad(cmd, format!("effect {v}: the uid of a {name} effect")))?),
    };
    let l = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let g = l
        .props
        .group("effects")
        .and_then(|fx| fx.groups().find(|g| g.match_id == id && want.is_none_or(|u| g.uid == u)))
        .ok_or_else(|| bad(cmd, format!("layer {} has no {name} effect", l.name)))?;
    let index = effectcraft_render::audio::audio_effect_index(l, g.uid).ok_or_else(|| bad(cmd, format!("the {name} effect on layer {} is off", l.name)))?;
    Ok((g.uid, index))
}

/// Layer `lid`'s audio before its audio effect `index` over comp time `[a, b)` at [`ANALYSIS_RATE`].
fn audio_before(s: &Session, cid: ItemId, lid: LayerId, index: usize, a: Tick, b: Tick) -> Vec<f32> {
    let r = i64::from(ANALYSIS_RATE);
    let frames = usize::try_from(b.to_units_floor(r).saturating_sub(a.to_units_floor(r))).unwrap_or(0);
    effectcraft_render::audio::layer_audio_until(&s.project, s.footage.as_ref(), s.expr.as_deref(), cid, lid, index, a, frames, ANALYSIS_RATE)
}

/// Set property `prop` of effect group `uid` on layer `lid` to `v`, its keys removed: one undo step
/// `label`, merged with the same command's last step on that effect (`merge`).
#[allow(clippy::too_many_arguments)]
fn set_value(s: &mut Session, cid: ItemId, lid: LayerId, uid: u64, prop: &str, v: effectcraft_project::Value, label: &str, merge: &str) -> Result<()> {
    s.edit(label, Some(merge), |proj, _| {
        let l = proj.comp_mut(cid).ok_or(EngineError::NoComp)?.layer_mut(lid).ok_or(EngineError::NoComp)?;
        let pr = l.props.find_group_mut(uid).and_then(|g| g.prop_mut(prop)).ok_or_else(|| EngineError::Other(format!("the effect has no `{prop}`")))?;
        pr.keys.clear();
        pr.value = v;
        Ok(())
    })
}

/// `audio.noiseProfile {comp?, layer?, effect?, start?, end?}`: Noise Reduction's profile from the
/// layer's audio before the effect over `[start, end)` (comp seconds, clipped to the layer), or
/// over the layer's quietest half second.
fn noise_profile(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, NOISE_PROFILE)?;
    let (uid, index) = target(s, cid, lid, p, ar::NOISE_ID, "Noise Reduction", NOISE_PROFILE)?;
    let l = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let (lin, lout, name) = (l.in_point, l.out_point, l.name.clone());
    let span = (f_p(p, "start"), f_p(p, "end"));
    let (a, b) = if span.0.is_some() || span.1.is_some() {
        let a = span.0.map_or(lin, Tick::from_seconds_f64);
        let b = span.1.map_or(lout, Tick::from_seconds_f64);
        if b <= a || b <= lin || a >= lout {
            let why = format!("the span {:.3}-{:.3} s is outside layer {name} ({:.3}-{:.3} s)", a.seconds(), b.seconds(), lin.seconds(), lout.seconds());
            return Err(bad(NOISE_PROFILE, why));
        }
        (a.max(lin), b.min(lout))
    } else {
        let end = lout.min(lin + Tick::from_seconds_f64(PROFILE_SEARCH_SECONDS));
        let audio = audio_before(s, cid, lid, index, lin, end);
        let (start, len) = ar::quietest_span(&audio, ANALYSIS_RATE, 0.5).ok_or_else(|| bad(NOISE_PROFILE, format!("layer {name} has no audio")))?;
        let at = |f: usize| lin + Tick::from_seconds_f64(f as f64 / f64::from(ANALYSIS_RATE));
        (at(start), at(start + len))
    };
    let audio = audio_before(s, cid, lid, index, a, b);
    if audio.is_empty() {
        return Err(bad(NOISE_PROFILE, format!("layer {name} has no audio in the span")));
    }
    let prof = ar::noise_profile(&audio, ANALYSIS_RATE);
    let merge = format!("{NOISE_PROFILE}.{uid}");
    set_value(s, cid, lid, uid, ar::PROFILE, effectcraft_project::Value::Str(prof.to_json()), "Get Noise Profile", &merge)?;
    Ok(json!({"layer": lid.0, "effect": uid, "start": a.seconds(), "end": b.seconds(), "bins": prof.db.len()}))
}

/// `audio.detectHum {comp?, layer?, effect?}`: Hum Removal's fundamental from the first 10 s of the
/// layer's audio before the effect.
fn detect_hum(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, DETECT_HUM)?;
    let (uid, index) = target(s, cid, lid, p, ar::HUM_ID, "Hum Removal", DETECT_HUM)?;
    let l = s.project.comp(cid).and_then(|c| c.layer(lid)).ok_or(EngineError::NoComp)?;
    let (a, b) = (l.in_point, l.out_point.min(l.in_point + Tick::from_seconds_f64(HUM_SECONDS)));
    let audio = audio_before(s, cid, lid, index, a, b);
    let k = ar::detect_hum(&audio, ANALYSIS_RATE);
    let merge = format!("{DETECT_HUM}.{uid}");
    set_value(s, cid, lid, uid, "fundamental", effectcraft_project::Value::Enum(k as u32), "Detect Hum", &merge)?;
    let hz = ar::HUM_HZ.get(k).copied().unwrap_or(50.0);
    // Detect says what it found (the control has no other feedback).
    s.events.push(crate::Event::Toast { message: format!("Detected {hz} Hz hum"), error: false });
    Ok(json!({"layer": lid.0, "effect": uid, "fundamental": hz}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "audio.noiseProfile",
            "Get Noise Profile",
            [],
            None,
            "{comp?, layer?, effect? (uid of a Noise Reduction on the layer; default its first), start? (s, comp time), end? (s)} → {layer, effect, start, end, bins}. Learns the noise from the layer's audio before the effect over [start, end) (clipped to the layer; a span outside it is an error), or over the layer's quietest half second, and stores it in the effect: one undo step",
            has_comp,
            noise_profile
        ),
        cmd!(
            "audio.detectHum",
            "Detect Hum",
            [],
            None,
            "{comp?, layer?, effect? (uid of a Hum Removal on the layer; default its first)} → {layer, effect, fundamental: 50|60}. Listens to the first 10 s of the layer's audio before the effect and sets the effect's Fundamental: one undo step",
            has_comp,
            detect_hum
        ),
    ]
}

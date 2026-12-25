//! `clip.*` aliases of the layer commands the Edit view's clip menu uses, so
//! History and errors say "clip": `clip.speedDuration`, `clip.freezeFrame`, `clip.reverse`,
//! `clip.enableTimeRemap`, `clip.precompose`, `clip.revealSource` and, for the retiming,
//! `clip.retimeToTime`, `clip.addSpeedPoint`, `clip.resetTime`.
//!
//! Each runs its layer command (same parameters, same result) inside one grouped edit labelled
//! with the clip wording, and words the command's errors the same way. There is no second
//! implementation: a retime fix lands in `layer_time.rs` / `retime.rs` and the aliases follow.
//! They work in a sequence only (a plain composition keeps the layer commands).

use serde_json::{Value, json};

use super::edit_tracks::in_edit_view;
use super::{CommandSpec, app_more::grouped};
use crate::{EngineError, Result, Session, cmd};

/// (alias, the layer command it runs, the History label).
const ALIASES: [(&str, &str, &str); 9] = [
    ("clip.speedDuration", "layer.timeStretch", "Clip Speed / Duration"),
    ("clip.freezeFrame", "layer.freezeFrame", "Freeze Clip Frame"),
    ("clip.reverse", "layer.timeReverse", "Reverse Clip"),
    ("clip.enableTimeRemap", "layer.enableTimeRemap", "Enable Clip Time Remapping"),
    ("clip.precompose", "layer.precompose", "Group into One Clip"),
    ("clip.revealSource", "layer.revealSource", "Reveal Clip Source"),
    ("clip.retimeToTime", "layer.retimeToTime", "Stretch Clip to Playhead"),
    ("clip.addSpeedPoint", "layer.addSpeedPoint", "Add Clip Speed Point"),
    ("clip.resetTime", "layer.resetTime", "Reset Clip Time"),
];

/// The clip alias of layer command `layer_cmd` (the Edit view's dialogs run the layer commands
/// through it).
pub fn alias_of(layer_cmd: &str) -> Option<&'static str> {
    ALIASES.iter().find(|a| a.1 == layer_cmd).map(|a| a.0)
}

/// `text` with "layer" said as "clip": the command ids first, then the words (not inside other
/// words, not the start of a command id such as `layer.opacity`).
pub fn clip_wording(text: &str) -> String {
    let mut s = text.to_string();
    for (alias, layer_cmd, _) in ALIASES {
        s = s.replace(layer_cmd, alias);
    }
    let chars: Vec<char> = s.chars().collect();
    let lower: Vec<char> = chars.iter().map(|c| c.to_ascii_lowercase()).collect();
    let word = |i: usize, w: &str| lower.get(i..i + w.len()).is_some_and(|x| x.iter().copied().eq(w.chars()));
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        let starts_word = i == 0 || !chars[i - 1].is_alphanumeric();
        if starts_word && word(i, "layer") {
            let plural = word(i, "layers");
            let n = if plural { 6 } else { 5 };
            let after = chars.get(i + n).copied();
            let in_id = after == Some('.') && chars.get(i + n + 1).is_some_and(|c| c.is_alphabetic());
            if !after.is_some_and(char::is_alphanumeric) && !in_id {
                out.push_str(match (chars[i].is_uppercase(), plural) {
                    (true, true) => "Clips",
                    (true, false) => "Clip",
                    (false, true) => "clips",
                    (false, false) => "clip",
                });
                i += n;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// An error of a layer command, in clip wording (its command id becomes the alias's).
pub fn clip_error(e: EngineError) -> EngineError {
    match e {
        EngineError::BadParams { cmd, msg } => EngineError::BadParams { cmd: alias_of(&cmd).map(str::to_string).unwrap_or(cmd), msg: clip_wording(&msg) },
        EngineError::Disabled(cmd, why) => EngineError::Disabled(alias_of(&cmd).map(str::to_string).unwrap_or(cmd), clip_wording(&why)),
        EngineError::Other(m) => EngineError::Other(clip_wording(&m)),
        other => other,
    }
}

/// Run `layer_cmd` with `p` as one undo step named `label`; its errors say "clip".
fn run(s: &mut Session, p: &Value, layer_cmd: &str, label: &str) -> Result<Value> {
    let p = if p.is_null() { json!({}) } else { p.clone() };
    grouped(s, label, |s| s.execute(layer_cmd, p)).map_err(clip_error)
}

/// Hollistic: `clip.speedDuration {percent}` is the playback speed the Speed field shows (200 =
/// twice as fast, half as long), where `layer.timeStretch {percent}` is After Effects' Stretch
/// Factor (200 = half speed). `speed` says the same; `stretch` is the Stretch Factor.
fn speed_duration(s: &mut Session, p: &Value) -> Result<Value> {
    let mut p = if p.is_null() { json!({}) } else { p.clone() };
    if let Some(m) = p.as_object_mut()
        && let Some(v) = m.remove("percent")
        && !m.contains_key("speed")
    {
        m.insert("speed".into(), v);
    }
    // Hollistic: Smooth Motion. `smooth` sets the clips' frame blending in the same step; without
    // it the frame blending stays as it is (slowing a clip never turns it on by itself).
    let smooth = match p.as_object_mut().and_then(|m| m.remove("smooth")) {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .and_then(super::clip_actions::smooth_mode)
                .ok_or_else(|| EngineError::BadParams { cmd: "clip.speedDuration".into(), msg: format!("smooth is off, blend, flow or ai, not {v}") })?,
        ),
    };
    let cid = super::comp_id(s, &p)?;
    let ids = super::layers_p(s, &p).map(|x| x.1).unwrap_or_default();
    grouped(s, "Clip Speed / Duration", |s| {
        let r = s.execute("layer.timeStretch", p)?;
        if let Some(m) = smooth {
            s.edit("Clip Speed / Duration", None, |proj, _| {
                let c = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
                for l in c.layers.iter_mut().filter(|l| ids.contains(&l.id) && l.clip.as_ref().is_none_or(|c| c.video.is_some())) {
                    l.switches.frame_blend = m;
                }
                Ok(())
            })?;
        }
        Ok(r)
    })
    .map_err(clip_error)
}
fn freeze_frame(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.freezeFrame", "Freeze Clip Frame")
}
fn reverse(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.timeReverse", "Reverse Clip")
}
fn enable_time_remap(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.enableTimeRemap", "Enable Clip Time Remapping")
}
fn precompose(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.precompose", "Group into One Clip")
}
fn reveal_source(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.revealSource", "Reveal Clip Source")
}
fn retime_to_time(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.retimeToTime", "Stretch Clip to Playhead")
}
fn add_speed_point(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.addSpeedPoint", "Add Clip Speed Point")
}
fn reset_time(s: &mut Session, p: &Value) -> Result<Value> {
    run(s, p, "layer.resetTime", "Reset Clip Time")
}

/// The aliases: not journaled themselves, the layer command they run is (a replay would run both).
pub fn specs() -> Vec<CommandSpec> {
    specs_all().into_iter().map(|c| CommandSpec { journal: false, ..c }).collect()
}

fn specs_all() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "clip.speedDuration",
            "Clip Speed / Duration...",
            [],
            None,
            "{comp?, layers?, speed? | percent? (playback speed %: 200 = twice as fast, half as long; negative plays backwards over the same footage) | stretch? (Stretch Factor %: 200 = half speed) | duration? (s, more than 0), hold?: in|current|out, op?: reverse}: layer.timeStretch with clip wording (the selected clips and their linked parts)",
            in_edit_view,
            speed_duration
        ),
        cmd!("clip.freezeFrame", "Freeze Clip Frame", [], None, "{comp?, layers?}: layer.freezeFrame with clip wording", in_edit_view, freeze_frame),
        cmd!(
            "clip.reverse",
            "Reverse Clip",
            [],
            None,
            "{comp?, layers?}: layer.timeReverse with clip wording (the sound plays backwards too)",
            in_edit_view,
            reverse
        ),
        cmd!(
            "clip.enableTimeRemap",
            "Enable Clip Time Remapping",
            [],
            None,
            "{comp?, layers?, value?}: layer.enableTimeRemap with clip wording",
            in_edit_view,
            enable_time_remap
        ),
        cmd!(
            "clip.precompose",
            "Group into One Clip...",
            [],
            None,
            "{comp?, layers?, name?, mode?: move|leave, adjustDuration?, open?}: layer.precompose with clip wording (without `name` the UI asks for one)",
            in_edit_view,
            precompose
        ),
        cmd!(
            "clip.revealSource",
            "Reveal Clip Source in Project",
            [],
            None,
            "{comp?, layer?}: layer.revealSource with clip wording",
            in_edit_view,
            reveal_source
        ),
        cmd!(
            "clip.retimeToTime",
            "Stretch Clip to Playhead",
            [],
            None,
            "{comp?, layers?, edge?: end|start, time? (s, default the current time), curve?: keep|linear, merge?}: layer.retimeToTime with clip wording (through Time Remap)",
            in_edit_view,
            retime_to_time
        ),
        cmd!(
            "clip.addSpeedPoint",
            "Add Clip Speed Point",
            [],
            None,
            "{comp?, layers?, time? (s, default the current time)}: layer.addSpeedPoint with clip wording",
            in_edit_view,
            add_speed_point
        ),
        cmd!(
            "clip.resetTime",
            "Reset Clip Time",
            [],
            None,
            "{comp?, layers?, range?: shown|full, keepFlowRetime?: bool}: layer.resetTime with clip wording",
            in_edit_view,
            reset_time
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wording_says_clip_and_leaves_ids_and_other_words() {
        assert_eq!(clip_wording("select a layer first"), "select a clip first");
        assert_eq!(clip_wording("Layers are locked; the layer.opacity key stays"), "Clips are locked; the layer.opacity key stays");
        assert_eq!(clip_wording("layer.timeReverse: the player layered it"), "clip.reverse: the player layered it");
        assert_eq!(clip_wording("the locked layer, 2 layers"), "the locked clip, 2 clips");
    }

    #[test]
    fn every_alias_has_a_spec_and_a_layer_command() {
        let specs = specs();
        for (alias, _, _) in ALIASES {
            assert!(specs.iter().any(|s| s.id == alias), "{alias} has no spec");
        }
        assert_eq!(specs.len(), ALIASES.len());
        assert_eq!(alias_of("layer.timeReverse"), Some("clip.reverse"));
    }
}

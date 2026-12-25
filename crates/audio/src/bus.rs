//! Track and master audio buses (decision D-T1), without the `Session`.
//!
//! A bus is a Null layer at the bottom of a comp's stack marked with
//! [`effectcraft_project::Layer::audio_bus`]: the master bus of any comp or sequence, or a track
//! bus of a sequence's audio track. Its audio effects and Audio Levels process the sum of its
//! clips in the mixdown (`effectcraft-render`'s `audio_bus.rs`). The engine's `audio.bus.*`
//! commands and `audio.duck` call these inside their `Session::edit`.

use effectcraft_color::Label;
use effectcraft_effects::{audio_fx, audio_rack, audio_side};
use effectcraft_project::audio_mix::{self, AudioBus};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::edit_sequence;
use effectcraft_project::{Comp, GroupKind, ItemId, LayerId, LayerSource, Project};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::{Fault, Result};

/// The bus a command addresses: `master: true`, or `track: n` (0-based audio track of a sequence).
/// `track` is the parameter as given (`None` or `null` when absent).
pub fn bus_key(project: &Project, cid: ItemId, master: bool, track: Option<&Value>) -> Result<AudioBus> {
    match (master, track.filter(|v| !v.is_null())) {
        (true, Some(_)) => Err(Fault::bad("pass either `track` or `master`, not both")),
        (true, None) => Ok(AudioBus::Master),
        (false, None) => Err(Fault::bad("pass `track: n` (0-based audio track, 0 = A1) or `master: true`")),
        (false, Some(v)) => {
            let n = v.as_u64().ok_or_else(|| Fault::bad("track: a 0-based audio track index (0 = A1)"))?;
            let comp = project.comp(cid).ok_or(Fault::NoComp)?;
            let Some(edit) = comp.edit.as_ref() else {
                return Err(Fault::bad("track buses are for sequences (use `master: true` for a composition)"));
            };
            let count = edit.audio_tracks.len();
            match u16::try_from(n) {
                Ok(t) if usize::from(t) < count => Ok(AudioBus::Track(t)),
                _ => Err(Fault::bad(format!("no audio track {} (the sequence has {count})", n.saturating_add(1)))),
            }
        }
    }
}

/// The bus layer of `key` in comp `cid`, if it has one (the first in stack order).
pub fn existing(project: &Project, cid: ItemId, key: AudioBus) -> Option<LayerId> {
    let comp = project.comp(cid)?;
    audio_mix::bus_index(comp, key).and_then(|i| comp.layers.get(i)).map(|l| l.id)
}

/// Add the bus layer of `key` to comp `cid` (inside an edit): a shy Sea Foam Null at the bottom of
/// the stack with an Audio group, spanning the comp (decision D-T4).
pub fn create(proj: &mut Project, cid: ItemId, key: AudioBus) -> Result<LayerId> {
    let comp = proj.comp(cid).ok_or(Fault::NoComp)?.clone();
    if let Some(l) = audio_mix::bus_index(&comp, key).and_then(|i| comp.layers.get(i)) {
        return Ok(l.id);
    }
    let mut l = build::layer(proj, &comp, &key.layer_name(), LayerSource::Null, (comp.width, comp.height), None);
    l.audio_bus = Some(key);
    l.label = Label::SeaFoam;
    l.switches.shy = true;
    l.start_time = Tick::ZERO;
    l.in_point = Tick::ZERO;
    l.out_point = comp.duration;
    let mut ids = Ids(&mut proj.next_id);
    l.props.children.push(build::audio(&mut ids).into());
    let id = l.id;
    proj.comp_mut(cid).ok_or(Fault::NoComp)?.layers.push(l);
    Ok(id)
}

/// The audio lane of the first of `selected` that is a clip of comp `cid` with one
/// (the track `audio.bus.select` opens when it is given neither `track` nor `master`).
pub fn selected_audio_lane(project: &Project, selected: &[LayerId], cid: ItemId) -> Option<u16> {
    let comp = project.comp(cid)?;
    comp.edit.as_ref()?;
    selected.iter().find_map(|id| comp.layer(*id)?.clip.as_ref()?.audio)
}

/// The audio lane, other than `except` (the dialogue's), holding the longest single
/// clip of sequence `cid` (the music, in the Duck Music Under Dialogue dialog's defaults). `None`
/// when no clip is longer than every clip of another lane (no clips, or a tie).
pub fn longest_audio_lane(project: &Project, cid: ItemId, except: u16) -> Option<u16> {
    let comp = project.comp(cid)?;
    comp.edit.as_ref()?;
    let mut best: Option<(Tick, u16, bool)> = None; // length, lane, tied with another lane
    for l in comp.layers.iter() {
        let Some(lane) = l.clip.as_ref().and_then(|c| c.audio).filter(|lane| *lane != except) else { continue };
        let len = l.out_point - l.in_point;
        match best {
            Some((b, bl, _)) if len == b && lane != bl => best = Some((b, bl, true)),
            Some((b, ..)) if len <= b => {}
            _ => best = Some((len, lane, false)),
        }
    }
    best.and_then(|(_, lane, tied)| (!tied).then_some(lane))
}

/// The Duck Music Under Dialogue dialog's default `(music, dialogue)` lanes of a
/// sequence with `tracks` audio tracks: the dialogue is the selected clip's lane (A1 without one),
/// the music `longest(dialogue)`, the lane of the longest clip off the dialogue's lane
/// ([`longest_audio_lane`]), else the first other lane. The music is never the dialogue's lane.
pub fn duck_default_lanes(tracks: usize, selected: Option<u16>, longest: impl Fn(u16) -> Option<u16>) -> (u16, u16) {
    let ok = |l: &u16| usize::from(*l) < tracks;
    let dialogue = selected.filter(ok).unwrap_or(0);
    // The first lane other than the dialogue's (lane 0 when there is no other).
    let other = (0..tracks as u16).find(|l| *l != dialogue).unwrap_or(0);
    (longest(dialogue).filter(|m| ok(m) && *m != dialogue).unwrap_or(other), dialogue)
}

/// The most a bus level may be set to (dB).
pub const LEVEL_MAX_DB: f64 = 12.0;

/// `db` clamped to the bus level range (`None`: not a finite number).
pub fn clamp_level(db: Option<f64>) -> Option<f64> {
    db.filter(|v| v.is_finite()).map(|v| v.clamp(edit_sequence::SILENT_DB, LEVEL_MAX_DB))
}

/// The level of `key`'s bus has keyframes or an expression (a fader can't set it).
pub fn level_is_keyed(project: &Project, cid: ItemId, key: AudioBus) -> bool {
    existing(project, cid, key)
        .and_then(|id| project.comp(cid)?.layer(id))
        .and_then(|l| l.props.prop(edit_sequence::LEVELS))
        .is_some_and(|pr| pr.is_animated() || pr.has_expression())
}

/// Make the bus when it is missing and set its Audio Levels (both channels) to `db`.
pub fn set_level(proj: &mut Project, cid: ItemId, key: AudioBus, db: f64) -> Result<LayerId> {
    let id = create(proj, cid, key)?;
    let comp = proj.comp_mut(cid).ok_or(Fault::NoComp)?;
    let pr = comp.layers.iter_mut().find(|l| l.id == id).and_then(|l| l.props.prop_mut(edit_sequence::LEVELS));
    match pr {
        Some(pr) => pr.value = effectcraft_keyframe::Value::Vec2([db, db]),
        None => return Err(Fault::bad("the bus has no Audio Levels")),
    }
    Ok(id)
}

/// Every bus layer of `key` (the real one and any duplicates).
pub fn buses_of(comp: &Comp, key: AudioBus) -> Vec<LayerId> {
    comp.layers.iter().filter(|l| l.audio_bus == Some(key)).map(|l| l.id).collect()
}

/// The inert bus layers: duplicates the mixdown skips, and track buses whose audio
/// track is gone.
pub fn inert_buses(comp: &Comp) -> Vec<LayerId> {
    (0..comp.layers.len()).filter(|&i| comp.layers[i].audio_bus.is_some() && !audio_mix::is_live(comp, i)).map(|i| comp.layers[i].id).collect()
}

/// Before the inert buses `gone` of comp `cid` are deleted: a sidechain
/// parameter (Auto Duck's key, its value and keyframes) naming one of them names the live bus of
/// the same key instead. Duplicating a key bus leaves the original, the layer the key names,
/// inert: removing it stopped the ducking. A key without a live bus stays as it is.
pub fn retarget_sidechains(proj: &mut Project, cid: ItemId, gone: &[LayerId]) -> Result<()> {
    let comp = proj.comp_mut(cid).ok_or(Fault::NoComp)?;
    let map: Vec<(u64, u64)> = gone
        .iter()
        .filter_map(|g| {
            let key = comp.layer(*g)?.audio_bus?;
            let live = audio_mix::bus_index(comp, key).filter(|i| audio_mix::is_live(comp, *i))?;
            Some((g.0, comp.layers.get(live)?.id.0))
        })
        .collect();
    if map.is_empty() {
        return Ok(());
    }
    let to = |v: &mut effectcraft_keyframe::Value| {
        if let effectcraft_keyframe::Value::Layer(Some(id)) = v
            && let Some((_, live)) = map.iter().find(|(g, _)| g == id)
        {
            *v = effectcraft_keyframe::Value::Layer(Some(*live));
        }
    };
    for l in &mut comp.layers {
        let Some(fx) = l.props.sub_mut("effects") else { continue };
        for c in &mut fx.children {
            let Some(g) = c.as_group_mut() else { continue };
            let GroupKind::Effect { effect } = &g.kind else { continue };
            let Some(pid) = audio_rack::sidechain_param(effect) else { continue };
            if let Some(pr) = g.prop_mut(pid) {
                to(&mut pr.value);
                pr.keys.iter_mut().for_each(|k| to(&mut k.value));
            }
        }
    }
    Ok(())
}

/// Delete the layers `gone` of comp `cid`.
pub fn remove_layers(proj: &mut Project, cid: ItemId, gone: &[LayerId]) -> Result<()> {
    proj.comp_mut(cid).ok_or(Fault::NoComp)?.layers.retain(|l| !gone.contains(&l.id));
    Ok(())
}

/// Why the mixdown ignores bus layer `i` of `comp`, `None` when it uses it.
fn inert_reason(comp: &Comp, i: usize, key: AudioBus) -> Option<&'static str> {
    if audio_mix::is_live(comp, i) {
        None
    } else if audio_mix::bus_index(comp, key) != Some(i) {
        Some("a duplicate: the first bus of this track is used")
    } else if comp.edit.is_none() {
        Some("not a sequence: track buses work in sequences")
    } else {
        Some("its audio track no longer exists")
    }
}

/// `audio.bus.list`'s result: the comp's buses (key, layer, whether the mixdown uses it and why
/// not, its audio effects) and the sidechain notes.
pub fn list_json(comp: &Comp, cid: ItemId) -> Value {
    let mut out = vec![];
    // Sidechain effects whose key gives no key (a cycle, a missing layer, …).
    let notes = effectcraft_render::audio::sidechain_notes(comp);
    let note_of = |uid: u64| notes.iter().find(|n| n.effect == uid).map(|n| n.note);
    for (i, l) in comp.layers.iter().enumerate() {
        let Some(key) = l.audio_bus else { continue };
        let inert = inert_reason(comp, i, key);
        let effects: Vec<Value> = l
            .effects()
            .into_iter()
            .flat_map(|fx| fx.groups())
            .filter_map(|g| match &g.kind {
                GroupKind::Effect { effect } if audio_fx::is_audio_effect(effect) => Some(json!({
                    "uid": g.uid,
                    "effect": effect,
                    "name": g.name,
                    "enabled": g.enabled,
                    "layersOnly": audio_rack::layers_only(effect),
                    "sidechainNote": note_of(g.uid),
                })),
                _ => None,
            })
            .collect();
        let (bus, track) = match key {
            AudioBus::Master => ("master", Value::Null),
            AudioBus::Track(n) => ("track", json!(n)),
        };
        out.push(json!({"layer": l.id.0, "name": l.name, "bus": bus, "track": track, "live": inert.is_none(), "inert": inert, "effects": effects}));
    }
    let sidechain: Vec<Value> = notes.iter().map(|n| json!({"layer": n.layer.0, "effect": n.effect, "key": n.key.0, "note": n.note})).collect();
    json!({"comp": cid.0, "buses": out, "sidechainNotes": sidechain})
}

/// `audio.bus.addEffect`: the audio effect `name` (id or name) refers to.
pub fn audio_effect(name: &str) -> Result<&'static effectcraft_effects::EffectSpec> {
    let spec = effectcraft_effects::lookup(name).ok_or_else(|| Fault::bad(format!("unknown effect `{name}`")))?;
    if !audio_fx::is_audio_effect(spec.id) {
        return Err(Fault::bad(format!("{} is not an audio effect", spec.name)));
    }
    Ok(spec)
}

/// The Auto Duck parameters `audio.duck` sets besides the key: (parameter, value).
pub fn duck_settings(p: &Value) -> Result<Vec<(&'static str, f64)>> {
    let mut out = vec![];
    for (k, lo, hi) in [("amount", -48.0, 0.0), ("threshold", -96.0, 0.0), ("attack", 0.0, 2000.0), ("hold", 0.0, 5000.0), ("release", 1.0, 4000.0)] {
        if let Some(v) = p.get(k).filter(|v| !v.is_null()) {
            let v = v.as_f64().filter(|v| v.is_finite()).ok_or_else(|| Fault::bad(format!("`{k}`: a number ({lo} … {hi})")))?;
            out.push((k, v.clamp(lo, hi)));
        }
    }
    Ok(out)
}

/// Point the new Auto Duck `uid` of layer `target` at layer `key` and set `settings`
/// (their keyframes are removed).
pub fn set_duck(proj: &mut Project, cid: ItemId, target: LayerId, uid: u64, key: LayerId, settings: &[(&'static str, f64)]) -> Result<()> {
    let comp = proj.comp_mut(cid).ok_or(Fault::NoComp)?;
    let g = comp.layer_mut(target).and_then(|l| l.props.find_group_mut(uid)).ok_or_else(|| Fault::bad("the new Auto Duck is gone"))?;
    let mut set = |k: &str, v: effectcraft_keyframe::Value| {
        if let Some(pr) = g.prop_mut(k) {
            pr.keys.clear();
            pr.value = v;
        }
    };
    set(audio_side::SIDECHAIN, effectcraft_keyframe::Value::Layer(Some(key.0)));
    for (k, v) in settings {
        set(k, effectcraft_keyframe::Value::Scalar(*v));
    }
    Ok(())
}

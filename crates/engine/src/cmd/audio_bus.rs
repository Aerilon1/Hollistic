//! `audio.bus.*`: track and master audio buses (decision D-T1).
//!
//! A bus is a Null layer at the bottom of a comp's stack marked with
//! [`effectcraft_project::Layer::audio_bus`]: the master bus of any comp or sequence, or a track
//! bus of a sequence's audio track. Its audio effects and Audio Levels process the sum of its
//! clips in the mixdown (`effectcraft-render`'s `audio_bus.rs`). These commands create, fill,
//! select, list and remove them; everything else (Effect Controls, keyframes, presets, undo) works
//! on the bus as on any layer. Each command is one undo step.
//!
//! `audio.duck`: Auto Duck on a track bus listening to another track's bus (or on
//! layers listening to a layer), with both buses made when missing, in one undo step.

use effectcraft_audio::bus;
use effectcraft_effects::audio_rack;
use effectcraft_project::audio_mix::AudioBus;
use effectcraft_project::{ItemId, LayerId};
use serde_json::{Value, json};

use super::app_more::grouped;
use super::audio::lift;
use super::{CommandSpec, b_p, bad, comp_id, f_p, has_comp, str_p};
use crate::{EngineError, Result, Session, cmd, query};

/// The bus a command addresses: `master: true`, or `track: n` (0-based audio track of a sequence).
fn key(s: &Session, p: &Value, cid: ItemId, cmd: &str) -> Result<AudioBus> {
    bus::bus_key(&s.project, cid, b_p(p, "master").unwrap_or(false), p.get("track")).map_err(lift(cmd))
}

/// The bus layer of `key` in comp `cid`, if it has one (the first in stack order).
fn existing(s: &Session, cid: ItemId, key: AudioBus) -> Option<LayerId> {
    bus::existing(&s.project, cid, key)
}

/// The bus layer of `key`, made (one undo step) when missing.
fn ensure_bus(s: &mut Session, cid: ItemId, key: AudioBus) -> Result<LayerId> {
    if let Some(id) = existing(s, cid, key) {
        return Ok(id);
    }
    s.edit(&format!("Add {}", key.layer_name()), None, |proj, _| bus::create(proj, cid, key).map_err(lift("audio.bus.ensure")))
}

fn ensure(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let key = key(s, p, cid, "audio.bus.ensure")?;
    let id = ensure_bus(s, cid, key)?;
    Ok(json!({"layer": id.0}))
}

/// `audio.bus.ensure` + `effect.apply`, one undo step.
fn add_effect(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.bus.addEffect";
    let cid = comp_id(s, p)?;
    let key = key(s, p, cid, c)?;
    let name = str_p(p, "effect").ok_or_else(|| bad(c, "missing `effect` (id or name, e.g. Limiter)"))?;
    let spec = bus::audio_effect(name).map_err(lift(c))?;
    let apply = super::find("effect.apply").ok_or_else(|| EngineError::UnknownCommand("effect.apply".into()))?;
    let id = spec.id;
    let label = format!("Add {} to {}", spec.name, key.layer_name());
    grouped(s, &label, |s| {
        let layer = ensure_bus(s, cid, key)?;
        let r = (apply.run)(s, &json!({"comp": cid.0, "layers": [layer.0], "effect": id}))?;
        let layers_only = audio_rack::layers_only(id);
        Ok(json!({"layer": layer.0, "effects": r["effects"], "paths": r["paths"], "effect": id, "layersOnly": layers_only}))
    })
}

/// The audio lane of the first selected clip of comp `cid` that has one (the track
/// `audio.bus.select` opens when it is given neither `track` nor `master`).
pub fn selected_audio_lane(s: &Session, cid: ItemId) -> Option<u16> {
    bus::selected_audio_lane(&s.project, &s.state.selected_layers, cid)
}

/// The audio lane of the longest clip of comp `cid` off lane `except` (the Duck
/// dialog's music default; `except` is the dialogue's lane).
pub fn longest_audio_lane(s: &Session, cid: ItemId, except: u16) -> Option<u16> {
    bus::longest_audio_lane(&s.project, cid, except)
}

pub use bus::duck_default_lanes;

/// Ensure the bus, select it and show Effect Controls. with neither `track` nor
/// `master`, the bus of the selected clip's audio track.
fn select(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.bus.select";
    let cid = comp_id(s, p)?;
    let named = b_p(p, "master").unwrap_or(false) || p.get("track").is_some_and(|v| !v.is_null());
    let key = if named {
        key(s, p, cid, c)?
    } else {
        let lane = selected_audio_lane(s, cid).ok_or_else(|| bad(c, "select a clip on an audio track"))?;
        key(s, &json!({"track": lane}), cid, c)?
    };
    let id = ensure_bus(s, cid, key)?;
    s.state.selected_layers = vec![id];
    super::frontend(s, "window.panel", &json!({"panel": "effectControls"}))?;
    Ok(json!({"layer": id.0}))
}

/// `audio.bus.setLevel {comp?, track? | master?, db, merge?}`: make the bus when it is
/// missing and set its Audio Levels (both channels) to `db` (−96 … +12), in one edit (one undo step
/// even when the call makes the bus), folding into the previous step with the same `merge` key (a
/// fader drag). A bus whose level has keyframes or an expression is refused: edit it in the
/// Timeline.
fn set_level(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.bus.setLevel";
    let cid = comp_id(s, p)?;
    let key = key(s, p, cid, c)?;
    let db = bus::clamp_level(f_p(p, "db")).ok_or_else(|| bad(c, "missing `db` (the level in dB, −96 … 12)"))?;
    let merge = str_p(p, "merge").map(str::to_string);
    if bus::level_is_keyed(&s.project, cid, key) {
        let what = if key == AudioBus::Master { "the master level".to_string() } else { format!("the {} level", key.layer_name()) };
        return Err(bad(c, format!("{what} has keyframes: edit it in the Timeline")));
    }
    let id = s.edit(&format!("{} Level", key.layer_name()), merge.as_deref(), |proj, _| bus::set_level(proj, cid, key, db).map_err(lift(c)))?;
    Ok(json!({"layer": id.0, "db": db}))
}

/// Delete the bus layer of `key` (and any inert duplicates of it).
fn remove(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.bus.remove";
    let cid = comp_id(s, p)?;
    let key = key(s, p, cid, c)?;
    if existing(s, cid, key).is_none() {
        return Err(bad(c, format!("there is no {}", key.layer_name())));
    }
    let removed = s.edit(&format!("Remove {}", key.layer_name()), None, |proj, st| {
        let comp = proj.comp(cid).ok_or(EngineError::NoComp)?;
        let gone = bus::buses_of(comp, key);
        bus::remove_layers(proj, cid, &gone).map_err(lift(c))?;
        st.selected_layers.retain(|l| !gone.contains(l));
        Ok(gone)
    })?;
    Ok(json!({"removed": removed.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

/// Delete every inert bus layer of the comp (the duplicates the mixdown skips, and
/// track buses whose audio track is gone); the live buses stay. One undo step.
fn remove_inert(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.bus.removeInert";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    if bus::inert_buses(comp).is_empty() {
        return Ok(json!({"removed": Vec::<u64>::new()}));
    }
    let removed = s.edit("Remove Inert Buses", None, |proj, st| {
        let comp = proj.comp(cid).ok_or(EngineError::NoComp)?;
        let gone = bus::inert_buses(comp);
        bus::retarget_sidechains(proj, cid, &gone).map_err(lift(c))?; // Keys follow
        bus::remove_layers(proj, cid, &gone).map_err(lift(c))?;
        st.selected_layers.retain(|l| !gone.contains(l));
        Ok(gone)
    })?;
    Ok(json!({"removed": removed.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

/// The comp's buses: key, layer, whether the mixdown uses it (and why not), its audio effects.
fn list(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    Ok(bus::list_json(comp, cid))
}

/// Add Auto Duck to layer `target` of comp `cid` listening to layer `key`, with
/// `settings` (inside a grouped edit). Its effect uid.
fn add_duck(s: &mut Session, cid: ItemId, target: LayerId, key: LayerId, settings: &[(&'static str, f64)]) -> Result<u64> {
    let c = "audio.duck";
    let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [target.0], "effect": effectcraft_effects::audio_side::AUTODUCK_ID}))?;
    let uid = r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| bad(c, "Auto Duck couldn't be added"))?;
    s.edit("Auto Duck", None, |proj, _| bus::set_duck(proj, cid, target, uid, key, settings).map_err(lift(c)))?;
    Ok(uid)
}

/// `audio.duck`: Auto Duck that listens to another track (a sequence: on the `track`
/// bus, keyed by the `key` bus, both made when missing) or to a layer (`keyLayer`: on each of
/// `layers` / the selection). One undo step.
fn duck(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.duck";
    let cid = comp_id(s, p)?;
    let settings = bus::duck_settings(p).map_err(lift(c))?;
    if let Some(v) = p.get("keyLayer").filter(|v| !v.is_null()) {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let key = super::resolve_layer(comp, v).ok_or_else(|| bad(c, format!("no layer {v} for `keyLayer`")))?;
        if comp.layer(key).is_some_and(|l| l.audio_bus.is_some()) {
            return Err(bad(c, "`keyLayer` is a bus: a layer listens to layers (use `track` / `key` for buses)"));
        }
        let (_, ids) = super::layers_p(s, p)?;
        let ids: Vec<LayerId> = ids.into_iter().filter(|l| *l != key).collect();
        if ids.is_empty() {
            return Err(bad(c, "pass `layers` (or select them), other than `keyLayer`, to duck"));
        }
        let ids = super::unlocked(s, cid, ids, c)?;
        let effects = grouped(s, "Auto Duck", |s| ids.iter().map(|l| add_duck(s, cid, *l, key, &settings)).collect::<Result<Vec<u64>>>())?;
        return Ok(json!({"layers": ids.iter().map(|l| l.0).collect::<Vec<_>>(), "effects": effects, "keyLayer": key.0}));
    }
    let AudioBus::Track(track) = key(s, &json!({"track": p.get("track")}), cid, c)? else {
        return Err(bad(c, "pass `track` (the audio track to duck)"));
    };
    if p.get("key").is_none_or(Value::is_null) {
        return Err(bad(c, "pass `key` (the 0-based audio track to listen to) or `keyLayer`"));
    }
    let AudioBus::Track(k) = key(s, &json!({"track": p.get("key")}), cid, c)? else {
        return Err(bad(c, "pass `key` (the 0-based audio track to listen to)"));
    };
    if k == track {
        return Err(bad(c, "`track` and `key` are the same track: a track can't duck under itself"));
    }
    let label = format!("Duck {} Under {}", AudioBus::Track(track).layer_name(), AudioBus::Track(k).layer_name());
    let (bus_layer, key_bus, effect) = grouped(s, &label, |s| {
        let key_bus = ensure_bus(s, cid, AudioBus::Track(k))?;
        let bus_layer = ensure_bus(s, cid, AudioBus::Track(track))?;
        let effect = add_duck(s, cid, bus_layer, key_bus, &settings)?;
        Ok((bus_layer, key_bus, effect))
    })?;
    Ok(json!({"layer": bus_layer.0, "keyLayer": key_bus.0, "effect": effect, "track": track, "key": k}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "audio.duck",
            "Duck Music Under Dialogue",
            [],
            None,
            "{comp?, track: n, key: n (0-based audio tracks of a sequence: duck `track` while `key` plays), amount?: dB (-48…0, -12), threshold?: dB (-96…0, -36), attack?: ms, hold?: ms, release?: ms} → {layer, keyLayer, effect, track, key}: makes both track buses when missing and adds Auto Duck to the `track` bus listening to the `key` bus (its sum after its effects, before its fader). Or {comp?, layers? (default: the selection), keyLayer: id|#n|name, amount?, …} → {layers, effects, keyLayer}: Auto Duck on each layer listening to `keyLayer`. One undo step. Without parameters the menu row opens a dialog",
            has_comp,
            duck
        ),
        cmd!(
            "audio.bus.ensure",
            "Audio Bus",
            [],
            None,
            "{comp?, track? (0-based audio track of a sequence, 0 = A1), master?: true} → {layer}. The bus layer (a shy Null at the bottom of the stack named \"A1 Bus\" / \"Master Audio\"), made when missing (one undo step)",
            has_comp,
            ensure
        ),
        cmd!(
            "audio.bus.addEffect",
            "Add Bus Audio Effect",
            [],
            None,
            "{comp?, track? (0-based audio track), master?: true, effect: id|name (an audio effect, e.g. Limiter)} → {layer, effects, paths, effect, layersOnly}. Makes the bus when missing and applies the effect to it: one undo step. layersOnly: the effect passes through on a bus",
            has_comp,
            add_effect
        ),
        cmd!(
            "audio.bus.select",
            "Track Audio Effects",
            [],
            None,
            "{comp?, track? (0-based audio track), master?: true} → {layer}. Makes the bus when missing, selects it and shows Effect Controls. With neither `track` nor `master`: the bus of the selected clip's audio track",
            has_comp,
            select
        ),
        cmd!(
            "audio.bus.setLevel",
            "Set Bus Level",
            [],
            None,
            "{comp?, track? (0-based audio track), master?: true, db: -96…12, merge?: key} → {layer, db}. Makes the bus when missing and sets its Audio Levels (both channels): one undo step, which a repeated `merge` key folds into. Refused when the level has keyframes",
            has_comp,
            set_level
        ),
        cmd!(
            "audio.bus.remove",
            "Remove Bus",
            [],
            None,
            "{comp?, track? (0-based audio track), master?: true} → {removed}. Deletes the bus layer and its effects",
            has_comp,
            remove
        ),
        cmd!(
            "audio.bus.removeInert",
            "Remove Inert Buses",
            [],
            None,
            "{comp?} → {removed}. Deletes the bus layers the mixdown ignores (duplicates of a bus, track buses whose audio track is gone); the used buses stay. No-op (no undo step) without any",
            has_comp,
            remove_inert
        ),
        query!(
            "audio.bus.list",
            "Audio Buses",
            "{comp?} → {comp, buses: [{layer, name, bus: master|track, track, live, inert (why the mixdown ignores it), effects: [{uid, effect, name, enabled, layersOnly, sidechainNote (why its sidechain gives no key, or null)}]}], sidechainNotes: [{layer, effect, key, note}] (every sidechain effect of the comp, layers too, whose key is refused: a cycle, a missing layer, the master bus, a bus keying a layer)}",
            list
        ),
    ]
}

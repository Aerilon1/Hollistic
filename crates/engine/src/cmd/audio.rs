//! Loudness commands: Composition ▸ Analyze Loudness... (`audio.analyzeLoudness`,
//! `audio.lastLoudness`), the preview meter's snapshot for scripts (`audio.meter`) and the Audio
//! panel's Reset (`audio.resetLoudness`, a frontend command); and Layer ▸ Audio ▸ Normalize
//! Audio... (`audio.normalize`, see [`normalize`]); the EQ presets (`audio.eqPreset`, see
//! [`eq_preset`]).
//!
//! The logic lives in [`effectcraft_audio`] (the meter slot, the measuring, the
//! Normalize planning, the EQ preset write); this module keeps the specs, the parameter parsing,
//! the analysis jobs and the `Session` edits. The measuring is BS.1770-4 / EBU R128 (a mono
//! signal as dual mono), over the same mixdown the preview and the export use.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use effectcraft_audio::measure::{self, SpanRequest};
use effectcraft_audio::normalize::{self, Grouping, MeasuringCopy, Mode, Planned, Unmeasurable};
use effectcraft_audio::{Fault, eq};
use effectcraft_project::{Comp, ItemId, LayerId, audio_tracks};
use effectcraft_render::LayerCache;
use serde_json::{Value, json};

use super::edit_tracks::{expand_links, link_of, shift_levels, with_seq};
use super::{CommandSpec, always, b_p, bad, comp_id, f_p, frontend, has_comp, layers_p, str_p, unlocked};
use crate::jobs::Apply;
use crate::tracking::lock;
use crate::{EngineError, Result, Session, cmd, query};

// The UI publishes the preview meter's snapshot through these (`audio.meter` reads it).
pub use effectcraft_audio::meter::{preview_meter, set_preview_meter};

/// A refusal of the audio crate as the engine reports it for command `c`.
pub(super) fn lift(c: &str) -> impl Fn(Fault) -> EngineError + '_ {
    move |f| match f {
        Fault::NoComp => EngineError::NoComp,
        Fault::Bad(m) => bad(c, m),
    }
}

/// One finished analysis.
#[derive(Clone)]
struct Stored {
    /// `Session::revision` when the analysis started: the result is stale once it differs.
    revision: u64,
    result: Value,
    /// The session's layer cache (the key's address). The weak reference keeps that
    /// allocation, so a dropped session's address is never given to a new session (which would
    /// read the old result); entries of dropped sessions are pruned on the next store.
    owner: std::sync::Weak<LayerCache>,
}

/// The last analysis per (session, comp). Not saved in the project. The session part keeps two
/// sessions of one process (tests) from reading each other's results.
static LAST: Mutex<BTreeMap<(usize, u64), Stored>> = Mutex::new(BTreeMap::new());

/// Identifies a session within the process: its layer cache is its own `Arc`.
fn session_key(s: &Session) -> usize {
    Arc::as_ptr(&s.layer_cache) as *const () as usize
}

/// `audio.analyzeLoudness`.
fn analyze(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.analyzeLoudness";
    let cid = comp_id(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let name = s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    let req =
        SpanRequest { span: str_p(p, "span"), bounds_given: p.get("start").is_some() || p.get("end").is_some(), start: f_p(p, "start"), end: f_p(p, "end") };
    let (start, end) = measure::analysis_span(comp, &req).map_err(lift(c))?;
    let rate = measure::analysis_rate(f_p(p, "rate"));
    let curve = b_p(p, "curve").unwrap_or(false);
    let wait = b_p(p, "wait").unwrap_or(false);
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    let (revision, key) = (s.revision, (session_key(s), cid.0));
    if !wait {
        // Show the result where it lands: the Audio panel (a frontend event; headless ignores it).
        s.events.push(crate::Event::Frontend { command: "window.panel".into(), params: json!({"panel": "audio"}) });
    }
    s.spawn_task("loudness", format!("Analyze Loudness: {name}"), wait, move |ctl| {
        let m = measure::measure(&project, footage.as_ref(), expr.as_deref(), cid, start, end, rate, curve, &|d, t| ctl.progress(d, t))?;
        let apply: Apply = Box::new(move |sess: &mut Session| {
            let mut result = measure::stored_result(&m, curve, cid, rate, start, end);
            {
                let mut last = lock(&LAST);
                last.retain(|_, st| st.owner.strong_count() > 0);
                last.insert(key, Stored { revision, result: result.clone(), owner: Arc::downgrade(&sess.layer_cache) });
            }
            result["toast"] = json!(measure::toast(&m.snapshot));
            Ok(result)
        });
        Ok(apply)
    })
}

/// The last finished analysis of a comp (`audio.lastLoudness`).
pub struct LastAnalysis {
    /// What `audio.analyzeLoudness` returned (without the toast).
    pub result: Value,
    /// `Session::revision` when it started.
    pub revision: u64,
    /// The project changed since.
    pub stale: bool,
}

/// The last analysis of `comp` in this session, `None` before the first one finished.
pub fn last_analysis(s: &Session, comp: ItemId) -> Option<LastAnalysis> {
    let st = lock(&LAST).get(&(session_key(s), comp.0)).cloned()?;
    Some(LastAnalysis { stale: st.revision != s.revision, revision: st.revision, result: st.result })
}

/// `audio.lastLoudness`: the last finished analysis of the comp, `null` when there is none.
fn last(s: &mut Session, p: &Value) -> Result<Value> {
    let cid = comp_id(s, p)?;
    Ok(match last_analysis(s, cid) {
        Some(a) => json!({"result": a.result, "revision": a.revision, "stale": a.stale}),
        None => Value::Null,
    })
}

/// `audio.meter`: the preview's current snapshot, `null` when nothing plays (or headless).
fn meter(_: &mut Session, _: &Value) -> Result<Value> {
    Ok(preview_meter().and_then(|s| serde_json::to_value(s).ok()).unwrap_or(Value::Null))
}

/// `audio.resetLoudness`: the UI clears the running meter (play start does it too).
fn reset(s: &mut Session, p: &Value) -> Result<Value> {
    set_preview_meter(None);
    frontend(s, "audio.resetLoudness", p)
}

// ---------------------------------------------------------------------------------------------
// audio.normalize
// ---------------------------------------------------------------------------------------------

/// `audio.normalize`: bring each clip to a loudness or peak target by shifting its Audio Levels.
/// Each clip is measured alone, as it sounds (its own Audio Levels, fades and effects, in the
/// span it plays), in a copy of the project where nothing else sounds and its track is at 0 dB.
fn normalize(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.normalize";
    let mode_name = str_p(p, "mode").unwrap_or("loudness");
    let Some(mode) = Mode::parse(mode_name) else {
        return Err(bad(c, format!("mode: loudness|peak, not `{mode_name}`")));
    };
    let target = f_p(p, "target").unwrap_or(if mode == Mode::Loudness { -16.0 } else { -1.0 });
    let ceiling = f_p(p, "ceiling").unwrap_or(-1.0);
    let true_peak = b_p(p, "truePeak").unwrap_or(true);
    let together = b_p(p, "together").unwrap_or(false);
    normalize::check_levels(target, ceiling).map_err(lift(c))?;
    let wait = b_p(p, "wait").unwrap_or(false);
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let sequence = comp.edit.is_some();
    let ids = if sequence { expand_links(comp, &ids) } else { ids };
    let ids = unlocked(s, cid, ids, c)?;
    if ids.is_empty() {
        return Err(bad(c, "select the clips to normalize"));
    }
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    let Grouping { groups, skipped } = normalize::group_clips(&project, cid, &ids, sequence, together, &link_of).map_err(lift(c))?;
    let comp = project.comp(cid).ok_or(EngineError::NoComp)?;
    let prints = normalize::prints(comp, &groups);
    // The clips measured before their ducking, named in the result.
    let ducked: Vec<(LayerId, String)> = groups
        .iter()
        .flat_map(|g| normalize::measured_before_ducking(&project, comp, &g.ids))
        .map(|id| (id, comp.layer(id).map(|l| l.name.clone()).unwrap_or_default()))
        .collect();
    let rate = normalize::RATE;
    let frame_counts = normalize::frame_counts(&groups, rate);
    let total: u64 = frame_counts.iter().sum();
    let name = s.project.item(cid).map(|i| i.name.clone()).unwrap_or_default();
    s.spawn_task("normalize", format!("Normalize Audio: {name}"), wait, move |ctl| {
        let mut copy = MeasuringCopy::new(&project, cid);
        let mut plans: Vec<Planned> = Vec::new();
        let mut unmeasurable: Unmeasurable = Vec::new();
        let mut done = 0u64;
        for (g, frames) in groups.iter().zip(&frame_counts) {
            copy.only(&g.ids);
            let base = done;
            let m =
                measure::measure(copy.project(), footage.as_ref(), expr.as_deref(), cid, g.start, g.end, rate, false, &|d, _| ctl.progress(base + d, total))?;
            done += frames;
            match normalize::plan_gain(mode, target, ceiling, true_peak, &m.snapshot) {
                Ok((measured, gain, limited)) => plans.push((g.ids.clone(), measured, gain, limited)),
                Err(why) => unmeasurable.push((g.ids.clone(), why)),
            }
        }
        let apply: Apply = Box::new(move |s: &mut Session| {
            let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
            normalize::check_prints(comp, &prints).map_err(lift(c))?;
            let shifts = normalize::shifts(&plans);
            if !shifts.is_empty() {
                let shift = |comp: &mut Comp| {
                    for l in comp.layers.iter_mut() {
                        if let Some((_, d)) = shifts.iter().find(|(id, _)| *id == l.id) {
                            shift_levels(l, *d);
                        }
                    }
                };
                s.edit("Normalize Audio", None, |proj, _| {
                    if proj.comp(cid).is_some_and(|c| c.edit.is_some()) {
                        with_seq(proj, cid, true, |_, comp, _| {
                            shift(comp);
                            Ok(())
                        })
                    } else {
                        shift(proj.comp_mut(cid).ok_or(EngineError::NoComp)?);
                        Ok(())
                    }
                })?;
            }
            let mut result = normalize::summary(mode, target, true_peak, together, &plans, &unmeasurable, skipped);
            normalize::note_ducking(&mut result, &ducked);
            Ok(result)
        });
        Ok(apply)
    })
}

// ------------------------------------------------------------------ EQ presets

pub const EQ_PRESET: &str = "audio.eqPreset";

/// `audio.eqPreset`: preset `preset` ([`effectcraft_effects::audio_eq::PRESETS`]) on each layer's EQ: the one given by
/// `effect` (its uid), else the layer's first EQ, else a new EQ. Every band slot, Output Gain and
/// Auto Gain are set (their keyframes are removed). One undo step for all the layers.
fn eq_preset(s: &mut Session, p: &Value) -> Result<Value> {
    let Some(id) = str_p(p, "preset") else { return Err(bad(EQ_PRESET, format!("`preset`: one of {}", eq::known_presets()))) };
    let Some(pr) = effectcraft_effects::audio_eq::preset(id) else { return Err(bad(EQ_PRESET, format!("preset `{id}`: one of {}", eq::known_presets()))) };
    let effect = match p.get("effect") {
        None | Some(Value::Null) => None,
        Some(v) => Some(v.as_u64().ok_or_else(|| bad(EQ_PRESET, format!("effect {v}: the uid of an EQ")))?),
    };
    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(EQ_PRESET, "select the layers to apply the EQ preset to"));
    }
    let ids = unlocked(s, cid, ids, EQ_PRESET)?;
    let snap = s.project.clone();
    let history = s.history.clone();
    let label = "Apply EQ Preset";
    // A layer that takes no EQ (a camera in the selection) failed after the
    // layers before it got one: now nothing is left behind and the history is as it was.
    let run = |s: &mut Session| -> Result<Vec<(LayerId, u64, bool)>> {
        // Each layer's EQ: the given one, its first, or a new one.
        let mut fx: Vec<(LayerId, u64, bool)> = vec![];
        for lid in &ids {
            let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
            let existing = eq::find_eq(comp, *lid, effect);
            let (uid, fresh) = match (existing, effect) {
                (Some(u), _) => (u, false),
                (None, Some(u)) => return Err(bad(EQ_PRESET, format!("layer {} has no EQ {u}", lid.0))),
                (None, None) => {
                    let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": effectcraft_effects::audio_eq::ID}))?;
                    (r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| bad(EQ_PRESET, "the EQ couldn't be added"))?, true)
                }
            };
            fx.push((*lid, uid, fresh));
        }
        let targets: Vec<(LayerId, u64)> = fx.iter().map(|(l, u, _)| (*l, *u)).collect();
        s.edit(label, None, |proj, _| eq::set_preset(proj, cid, &targets, pr).map_err(lift(EQ_PRESET)))?;
        Ok(fx)
    };
    let r = run(s);
    if r.is_err() {
        s.rollback_undo(label, &snap, history);
    } else {
        s.fold_undo(label, &snap, history);
    }
    let fx = r?;
    Ok(json!({
        "preset": pr.id,
        "layers": fx.iter().map(|(l, _, _)| l.0).collect::<Vec<_>>(),
        "effects": fx.iter().map(|(_, u, _)| *u).collect::<Vec<_>>(),
        "added": fx.iter().map(|(_, _, f)| *f).collect::<Vec<_>>(),
    }))
}

// ------------------------------------------------------------------ audio.setTrack

/// `audio.setTrack {comp?, layers?, track}`: the Audio Track popup of each layer (the logic is
/// `effectcraft_project::audio_tracks::set_track`). In a sequence a clip's linked parts (its
/// detached sound) follow; layers whose file has one track are skipped. One undo step.
fn set_track(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "audio.setTrack";
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let ids = if comp.edit.is_some() { expand_links(comp, &ids) } else { ids };
    let ids = unlocked(s, cid, ids, c)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let with: Vec<LayerId> = ids.into_iter().filter(|id| comp.layer(*id).is_some_and(|l| !audio_tracks::layer_options(l).is_empty())).collect();
    if with.is_empty() {
        return Err(bad(c, "select clips whose file has several audio tracks"));
    }
    // After the layers, so Layer ▸ Audio ▸ Audio Track… on a one-track layer
    // (no form: no `track`) says what to select.
    let Some(track) = p.get("track").and_then(Value::as_u64).and_then(|t| u32::try_from(t).ok()) else {
        return Err(bad(c, "`track`: the track number, 0 for the file's first"));
    };
    // Refuse before editing when any of them lacks the track.
    let mut probe = comp.clone();
    for id in &with {
        if let Some(l) = probe.layer_mut(*id) {
            audio_tracks::set_track(l, track).map_err(|m| bad(c, m))?;
        }
    }
    s.edit("Audio Track", None, |proj, _| {
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for id in &with {
            if let Some(l) = comp.layer_mut(*id) {
                audio_tracks::set_track(l, track).map_err(|m| bad(c, m))?;
            }
        }
        Ok(())
    })?;
    Ok(json!({"track": track, "layers": with.iter().map(|l| l.0).collect::<Vec<_>>()}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "audio.setTrack",
            "Audio Track...",
            [],
            None,
            "{comp?, layers?, track (0 = the file's first audio track; the popup's \"1: ...\" is track 0)} → {track, layers}. Sets the layers' Audio Track popup (a sequence clip's linked sound follows); refuses a track the file doesn't have: one undo step",
            has_comp,
            set_track
        ),
        cmd!(
            "audio.analyzeLoudness",
            "Analyze Loudness...",
            ["Clip", "Timeline"],
            None,
            "{comp?, span?: workArea|comp|custom (default workArea; custom when start / end is given), start? (s), end? (s), rate? (48000), curve?: bool (short-term loudness at 1 Hz), wait?: bool} → {integrated, lra, truePeak, samplePeak, maxMomentary, maxShortTerm, seconds, curve?} (LUFS / LU / dBTP, null when silent). Measures the project as it plays now (switches, solo, audio effects); Render Settings overrides and Output Module gain are not applied",
            has_comp,
            analyze
        ),
        query!(
            "audio.lastLoudness",
            "Last Loudness Analysis",
            "{comp?} → {result, revision, stale} | null (the last audio.analyzeLoudness of the comp; stale once the project changed since)",
            last
        ),
        query!(
            "audio.meter",
            "Preview Loudness",
            "{} → {momentary, shortTerm, integrated, lra, truePeak, samplePeak, maxMomentary, maxShortTerm, seconds} | null (what the preview is playing)",
            meter
        ),
        cmd!("audio.resetLoudness", "Reset Loudness Meter", [], None, "{}", always, reset),
        cmd!(
            "audio.normalize",
            "Normalize Audio...",
            ["Clip", "Audio"],
            None,
            "{comp?, layers?, mode?: loudness|peak (default loudness), target? (LUFS, or dBTP / dBFS in peak mode; default -16 / -1), ceiling? (dBTP the true peak may reach in loudness mode, default -1), truePeak?: bool (peak mode: true peak instead of sample peak, default true), together?: bool (measure all the clips as one programme, in their timeline positions, and give them one gain; default false), wait?: bool} → {mode, target, layers: [{layer, measured, gain, limited?}], skipped: [{layer, reason}]}. Measures each clip alone as it plays (its own Audio Levels, fades and effects; not its track volume, buses or export settings) and shifts its Audio Levels by the gain: one undo step. Refuses when a clip changed while it was measured. A linked picture + sound pair in a sequence is one clip; with `together` the whole selection is one",
            has_comp,
            normalize
        ),
        cmd!(
            "audio.eqPreset",
            "Apply EQ Preset",
            [],
            None,
            "{comp?, layers?, effect? (uid of an EQ on the layer; default the layer's first EQ, or a new one), preset: voiceLowRolloff|voicePresence|voiceDeMud|voiceTelephone|humNotch50|humNotch60|bassBoost|trebleBoost|rumbleCut} → {preset, layers, effects, added}. Sets every band, Output Gain and Auto Gain of the EQ (their keyframes are removed): one undo step",
            has_comp,
            eq_preset
        ),
    ]
}

//! The processed-audio cache's commands, build job and pins.
//! The cache itself (keys, chunks, the mixer step,
//! `prepare`) is `effectcraft_render::audio::processed_audio`; this file is the session's side.
//!
//! - `audio.buildCache {comp?, layers?, effect?, rate?, wait?}`: a background job (kind
//!   [`JOB_KIND`]) that renders the chunks the mixdown asked for (or every chunk of the named
//!   layers' spans) into the cache. Its apply step edits nothing: no undo entry. The desktop app
//!   starts it when chunks are requested (`audio_cache_ui::watch`).
//! - `audio.cacheStatus {comp?, layers?, rate?, queue?}`: per cached effect `{layer, effect,
//!   state: ready | building | pending | failed | unsupported, progress, why?}`.
//! - `audio.cancelCache {comp?, layers?}`: drops the queued chunks and stops the job (finished
//!   chunks stay).
//! - [`prepare_render`]: the Render Queue's step before an item's first frame (an export never
//!   writes the dry sound); [`pins`]: the open project's entries for the cache budget.

use effectcraft_cachestore::PinGuard;
use effectcraft_project::render_queue::{CurrentOrOff, EffectsMode, RenderQueueItem, RenderSettings};
use effectcraft_project::{ItemId, LayerId};
use effectcraft_render::audio::processed_audio::{self as pa, Request};
use effectcraft_render::{ExprHost, FootageSource};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use crate::commands::{CommandSpec, always, b_p, bad, comp_id, f_p, has_comp, layer_p, layers_p, str_p, unlocked};
use crate::jobs::Apply;
use crate::{EngineError, Result, Session, cmd, query};

// The separator Voice Isolation's render calls (the ML worker in the app; the
// regression CPU tier installs a stand-in).
pub use effectcraft_effects::audio_rack::cached::{SeparateReq, Separator, set_separator};
use effectcraft_effects::audio_voice;

/// The build job's kind (one runs at a time: the desktop app looks for it in `Session::tasks`).
pub const JOB_KIND: &str = "audioCache";

/// The rate the preview mixes at (Settings ▸ Audio ▸ Preview Sample Rate).
fn preview_rate(s: &Session) -> u32 {
    s.prefs.audio.preview_sample_rate.max(8_000)
}

fn rate_p(s: &Session, p: &Value) -> u32 {
    f_p(p, "rate").map_or_else(|| preview_rate(s), |r| r.round().clamp(8_000.0, 192_000.0) as u32)
}

/// The layers a command names (`None`: none named).
fn named_layers(s: &Session, p: &Value) -> Result<Option<(ItemId, Vec<LayerId>)>> {
    if p.get("layers").is_some() || p.get("layer").is_some() { layers_p(s, p).map(Some) } else { Ok(None) }
}

/// A finished audio processing job's toast (the chunk count is in `chunks`).
pub const READY: &str = "The processed audio is ready.";

fn build(s: &mut Session, p: &Value) -> Result<Value> {
    let rate = rate_p(s, p);
    let effect = p.get("effect").and_then(Value::as_u64);
    let reqs: Vec<Request> = match named_layers(s, p)? {
        Some((cid, ids)) => {
            // Asked for by name: forget their failures (Retry) and queue every chunk of their spans.
            pa::clear_failures(|c, l, e| c == cid && ids.contains(&l) && effect.is_none_or(|x| x == e));
            pa::status(&s.project, cid, Some(&ids), rate, true);
            pa::take_requests().into_iter().filter(|r| r.comp == cid && ids.contains(&r.layer) && effect.is_none_or(|x| x == r.effect)).collect()
        }
        None => pa::take_requests(),
    };
    if reqs.is_empty() {
        return Ok(json!({"chunks": 0, "failed": [], "toast": "Processed audio is up to date"}));
    }
    let wait = b_p(p, "wait").unwrap_or(false);
    let (project, footage, expr) = (s.project.clone(), s.footage.clone(), s.expr.clone());
    s.spawn_task(JOB_KIND, "Processing audio", wait, move |ctl| {
        // Started by the mixdown: not announced unless it fails.
        ctl.quiet();
        let report = pa::run(&project, footage.as_ref(), expr.as_deref(), reqs, false, &mut |_, done, total| ctl.progress(done as u64, total as u64), &|| {
            ctl.cancelled()
        })?; // `pa::CANCELLED` is `render_queue::CANCELLED`
        let failed: Vec<Value> = report.failed.iter().map(|(r, why)| json!({"layer": r.layer.0, "effect": r.effect, "chunk": r.chunk, "why": why})).collect();
        if report.built == 0
            && let Some((_, why)) = report.failed.first()
        {
            return Err(format!("Processing audio failed: {why}"));
        }
        let built = report.built;
        // Best (or Music) ran Fast on this card: said, and announced though quiet.
        let note = (report.fell_back > 0).then_some(effectcraft_effects::audio_rack::cached::FELL_BACK);
        if let Some(n) = note {
            ctl.message(n);
            ctl.loud();
        }
        let toast = match note {
            Some(n) => format!("{READY} {n}"),
            None => READY.to_string(),
        };
        let apply: Apply = Box::new(move |_: &mut Session| Ok(json!({"chunks": built, "failed": failed, "toast": toast, "note": note})));
        Ok(apply)
    })
}

/// One status row as the command returns it.
pub fn status_json(st: &pa::Status) -> Value {
    let mut v = json!({
        "comp": st.plan.comp.0,
        "layer": st.plan.layer.0,
        "effect": st.plan.effect,
        "effectId": st.plan.id,
        "name": st.plan.name,
        "mode": st.plan.mode.id(),
        "state": st.state.id(),
        "progress": st.progress(),
        "ready": st.ready,
        "chunks": st.total,
    });
    if let Some(w) = &st.why {
        v["why"] = json!(w);
    }
    v
}

fn status(s: &mut Session, p: &Value) -> Result<Value> {
    let rate = rate_p(s, p);
    let queue = b_p(p, "queue").unwrap_or(false);
    let (cid, ids) = match named_layers(s, p)? {
        Some((c, ids)) => (c, Some(ids)),
        None => (comp_id(s, p)?, None),
    };
    let rows = pa::status(&s.project, cid, ids.as_deref(), rate, queue);
    let building = s.tasks.iter().any(|t| t.kind == JOB_KIND);
    Ok(json!({"effects": rows.iter().map(status_json).collect::<Vec<_>>(), "building": building, "rate": rate}))
}

fn cancel(s: &mut Session, p: &Value) -> Result<Value> {
    let named = named_layers(s, p)?;
    match &named {
        Some((cid, ids)) => pa::drop_requests(|r| r.comp == *cid && ids.contains(&r.layer)),
        None => pa::drop_requests(|_| true),
    }
    let jobs: Vec<String> = s.tasks.iter().filter(|t| t.kind == JOB_KIND).map(|t| format!("task:{}", t.id)).collect();
    let stopped = jobs.iter().fold(false, |a, j| s.cancel_job(j) | a);
    Ok(json!({"cancelled": stopped}))
}

/// The Render Queue's step before an item's first frame: build every missing chunk the comps of
/// its output modules hear over their spans at each module's audio rate (`note`: "Processing audio for <layer>"). A failure
/// or an unsupported precomp layer is `Err` naming the effect and layer; a stop is
/// `Err(render_queue::CANCELLED)`.
///
/// The modules come grouped as [`rendered_as`] groups them (the queue's pre-stages
/// share the copies).
pub(crate) fn prepare_render(
    project: &effectcraft_project::Project,
    groups: &[Rendered<'_>],
    footage: &dyn FootageSource,
    expr: Option<&dyn ExprHost>,
    note: &mut dyn FnMut(&str),
    cancel: &dyn Fn() -> bool,
) -> std::result::Result<usize, String> {
    // On the project as each module's Render Settings render it (the export mixes
    // that one: Effects ▸ All On, Solo Switches ▸ All Off), one copy per distinct setting and none
    // when nothing is overridden.
    let mut built = 0;
    for (copy, members) in groups {
        let project = copy.as_ref().unwrap_or(project);
        let spans = render_spans(project, members.iter().copied());
        let mut rates: Vec<u32> = spans.iter().map(|s| s.3).collect();
        rates.sort_unstable();
        rates.dedup();
        for rate in rates {
            let at: Vec<(ItemId, Tick, Tick)> = spans.iter().filter(|s| s.3 == rate).map(|s| (s.0, s.1, s.2)).collect();
            built += pa::prepare(project, footage, expr, &at, rate, note, cancel)?;
        }
    }
    Ok(built)
}

/// One group of [`rendered_as`]: the project as its items render it (`None`: as
/// it is) and the items.
pub(crate) type Rendered<'a> = (Option<effectcraft_project::Project>, Vec<&'a RenderQueueItem>);

/// `items` grouped by their [`overrides`], each group with the project as its
/// Render Settings render it (`exporter`'s rule, `Exporter::apply_render_settings`; no copy when
/// nothing is overridden). The export's pre-stages read it: the processed-audio prepare and pins,
/// Flow Retime's drawings and Remove Background's masks (Effects ▸ All On renders a layer whose Effects
/// switch is off; Frame Blending and Motion Blur, which the key leaves out, are applied too).
pub(crate) fn rendered_as<'a>(
    project: &effectcraft_project::Project,
    exporter: &dyn crate::render_queue::Exporter,
    items: impl IntoIterator<Item = &'a RenderQueueItem>,
) -> Vec<Rendered<'a>> {
    grouped(project, exporter, items, overrides, is_current) // Split out
}

/// [`rendered_as`] for Flow Retime's drawings pre-stage: grouped by every override
/// the export applies, Frame Blending too (the comp's switch decides Fill frames ▸ Good's implicit
/// instance, `comp_ai::fill_good`; the audio key leaves it out, so under Best Settings the
/// drawings were analysed inline by the export). No copy at all for a project no override can give
/// an analysis ([`flow_drawings::may_analyse`]): one group on the project as it is.
///
/// [`flow_drawings::may_analyse`]: effectcraft_render::flow_drawings::may_analyse
pub(crate) fn rendered_as_drawn<'a>(
    project: &effectcraft_project::Project,
    exporter: &dyn crate::render_queue::Exporter,
    items: impl IntoIterator<Item = &'a RenderQueueItem>,
) -> Vec<Rendered<'a>> {
    if !effectcraft_render::flow_drawings::may_analyse(project) {
        return vec![(None, items.into_iter().collect())];
    }
    let all = |s: &RenderSettings| (s.effects, s.solo, s.frame_blending, s.motion_blur_override());
    let current = all(&RenderSettings { effects: EffectsMode::Current, solo: CurrentOrOff::Current, ..RenderSettings::default() });
    grouped(project, exporter, items, all, |s| all(s) == current)
}

/// `items` grouped by `key` of their settings, each group with the project as they
/// render it (no copy where `current`).
fn grouped<'a, K: PartialEq>(
    project: &effectcraft_project::Project,
    exporter: &dyn crate::render_queue::Exporter,
    items: impl IntoIterator<Item = &'a RenderQueueItem>,
    key: impl Fn(&RenderSettings) -> K,
    current: impl Fn(&RenderSettings) -> bool,
) -> Vec<Rendered<'a>> {
    let mut groups: Vec<(K, Rendered<'a>)> = vec![];
    for m in items {
        let key = key(&m.settings);
        match groups.iter_mut().find(|g| g.0 == key) {
            Some(g) => g.1.1.push(m),
            None => {
                let copy = (!current(&m.settings)).then(|| {
                    let mut p = project.clone();
                    exporter.apply_render_settings(&mut p, &m.settings);
                    p
                });
                groups.push((key, (copy, vec![m])));
            }
        }
    }
    groups.into_iter().map(|g| g.1).collect()
}

/// The Render Settings overrides of `export::apply_render_settings` that change what
/// the mix hears: Effects and Solo Switches (Frame Blending and Motion Blur only set the comps'
/// video switches, which no sound reads). Items whose two are equal hear the same project. Keep
/// it in step with that function when upstream adds an override.
fn overrides(s: &RenderSettings) -> (EffectsMode, CurrentOrOff) {
    (s.effects, s.solo)
}

/// Whether the export hears the project as it is. the
/// default Best Settings template sets Frame Blending and Motion Blur to On for Checked Layers:
/// those alone made every item copy the project.
fn is_current(s: &RenderSettings) -> bool {
    overrides(s) == (EffectsMode::Current, CurrentOrOff::Current)
}

/// What [`prepare_render`] builds for queue items `items`: (comp, span start, end, audio rate) of
/// each one that writes audio.
fn render_spans<'a>(project: &effectcraft_project::Project, items: impl Iterator<Item = &'a RenderQueueItem>) -> Vec<(ItemId, Tick, Tick, u32)> {
    items
        .filter(|m| writes_audio(&m.output)) // Not for a format without sound
        .filter_map(|m| {
            let comp = project.comp(m.comp)?;
            let (a, b) = m.settings.span(comp);
            Some((m.comp, a, b, written_audio_rate(&m.output))) // The rate the export mixes at
        })
        .collect()
}

/// The rate an export mixes at and whether it writes sound: the export's own rule
/// (`render::processed_audio`, which the export reads and its tests pin).
pub use pa::{writes_audio, written_audio_rate};

/// The open project's processed-audio entries, pinned (every chunk of every cached effect at the
/// preview rate and each queued Render Queue item's audio rate). Empty without a cache root.
pub fn pins(s: &Session) -> Vec<PinGuard> {
    pa::pin(&pin_keys(s))
}

/// The chunk keys [`pins`] pins: the project's, and those of each queued item that
/// writes sound on the project as its Render Settings render it ([`rendered_as`], as the prepare
/// builds them), so a budget pass between an item's prepare and its read evicts none of them.
pub fn pin_keys(s: &Session) -> Vec<effectcraft_cachestore::Key> {
    let rates = pin_rates(s);
    let mut keys = pa::keys_in_use(&s.project, &rates);
    if let Some(exporter) = s.exporter.as_deref() {
        let queued = s.project.render_queue.iter().filter(|i| i.render && i.output_modules().any(writes_audio));
        for (copy, _) in rendered_as(&s.project, exporter, queued) {
            keys.extend(copy.map(|p| pa::keys_in_use(&p, &rates)).unwrap_or_default());
        }
        keys.sort_unstable();
        keys.dedup();
    }
    keys
}

/// The rates [`pins`] keeps: the preview's and every queued item's.
pub fn pin_rates(s: &Session) -> Vec<u32> {
    // At the rate each export mixes at, for every output module that writes sound
    // (Add Output Module's too, which the render prepares).
    let mut rates: Vec<u32> = std::iter::once(preview_rate(s))
        .chain(s.project.render_queue.iter().filter(|i| i.render).flat_map(|i| i.output_modules()).filter(|om| writes_audio(om)).map(written_audio_rate))
        .collect();
    rates.sort_unstable();
    rates.dedup();
    rates
}

// ---------------------------------------------------------------- Voice Isolation

const ISOLATE: &str = "audio.isolateVoice";

/// Enabled with a selected layer that has audio.
fn has_audio_layer(s: &Session) -> std::result::Result<(), String> {
    has_comp(s)?;
    let any = s
        .active_comp()
        .is_some_and(|c| s.state.selected_layers.iter().any(|id| c.layer(*id).is_some_and(|l| effectcraft_render::audio::audible(&s.project, l))));
    if any { Ok(()) } else { Err("select a layer with audio".into()) }
}

/// `audio.isolateVoice`: Voice Isolation on each named layer with audio (one undo step: added at
/// the top of the layer's audio effects, or the existing one updated), then `audio.buildCache`
/// for them (not part of the undo step).
fn isolate(s: &mut Session, p: &Value) -> Result<Value> {
    // `fast` or `best` (or `music`; absent: a new instance is Fast, an existing one keeps its mode).
    let mode = match str_p(p, "mode") {
        None => None,
        Some(m) => {
            Some(audio_voice::MODES.iter().position(|x| x.eq_ignore_ascii_case(m)).ok_or_else(|| bad(ISOLATE, format!("mode `{m}`: fast, best or music")))?
                as u32)
        }
    };
    let output = match str_p(p, "output") {
        None => None,
        Some(o) => Some(
            audio_voice::OUTPUTS
                .iter()
                .position(|x| x.eq_ignore_ascii_case(o))
                .ok_or_else(|| bad(ISOLATE, format!("output `{o}`: voice, background or both")))? as u32,
        ),
    };
    let amount = f_p(p, "amount").map(|a| a.clamp(0.0, 100.0));
    let (cid, ids) = layers_p(s, p)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let (with, without): (Vec<LayerId>, Vec<LayerId>) =
        ids.into_iter().partition(|id| comp.layer(*id).is_some_and(|l| effectcraft_render::audio::audible(&s.project, l)));
    let mut skipped: Vec<String> = without.iter().filter_map(|id| comp.layer(*id)).map(|l| l.name.clone()).collect();
    // No layers named and none of the selection (or nothing selected) has sound:
    // every layer of the sequence that has.
    let with = if with.is_empty() && p.get("layers").is_none() {
        skipped.clear();
        comp.layers.iter().filter(|l| effectcraft_render::audio::audible(&s.project, l)).map(|l| l.id).collect()
    } else {
        with
    };
    if with.is_empty() {
        return Err(bad(ISOLATE, "none of the layers has audio"));
    }
    let ids = unlocked(s, cid, with, ISOLATE)?;
    let snap = s.project.clone();
    let history = s.history.clone();
    let mut fx: Vec<(LayerId, u64, bool)> = vec![];
    for lid in &ids {
        let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
        let existing = comp.layer(*lid).and_then(|l| l.props.group("effects")).and_then(|g| g.groups().find(|g| g.match_id == audio_voice::ID).map(|g| g.uid));
        let (uid, fresh) = match existing {
            Some(u) => (u, false),
            None => {
                let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": audio_voice::ID}))?;
                (r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| bad(ISOLATE, "Voice Isolation couldn't be added"))?, true)
            }
        };
        fx.push((*lid, uid, fresh));
    }
    let label = "Isolate Voice";
    s.edit(label, None, |proj, _| {
        let cm = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for (lid, uid, fresh) in &fx {
            let l = cm.layer_mut(*lid).ok_or(EngineError::NoComp)?;
            let effects = l.props.sub_mut("effects").ok_or_else(|| bad(ISOLATE, "the layer has no effects"))?;
            // A new one goes first among the audio effects (its Source mode needs that).
            if *fresh && let Some(i) = effects.children.iter().position(|c| c.uid() == *uid) {
                let top = effects
                    .children
                    .iter()
                    .position(|c| c.as_group().is_some_and(|g| effectcraft_effects::audio_fx::is_audio_effect(&g.match_id)))
                    .unwrap_or(i);
                if top < i {
                    let g = effects.children.remove(i);
                    effects.children.insert(top, g);
                }
            }
            let g = l.props.find_group_mut(*uid).ok_or_else(|| bad(ISOLATE, "Voice Isolation is gone"))?;
            let mut set = |id: &str, v: effectcraft_project::Value| {
                if let Some(prop) = g.prop_mut(id) {
                    prop.keys.clear();
                    prop.value = v;
                }
            };
            if let Some(m) = mode {
                set("mode", effectcraft_project::Value::Enum(m));
            }
            if let Some(a) = amount {
                set("amount", effectcraft_project::Value::Scalar(a));
            }
            if let Some(o) = output {
                set("output", effectcraft_project::Value::Enum(o));
            }
        }
        Ok(())
    })?;
    s.fold_undo(label, &snap, history);
    let wait = b_p(p, "wait").unwrap_or(false);
    let layers: Vec<u64> = ids.iter().map(|l| l.0).collect();
    let built = s.execute("audio.buildCache", json!({"comp": cid.0, "layers": layers, "wait": wait}))?;
    let mut out = json!({
        "layers": fx.iter().map(|(l, _, _)| l.0).collect::<Vec<_>>(),
        "effects": fx.iter().map(|(_, u, _)| *u).collect::<Vec<_>>(),
        "added": fx.iter().map(|(_, _, f)| *f).collect::<Vec<_>>(),
        "skipped": skipped,
        "build": built,
    });
    if !skipped.is_empty() {
        out["note"] = json!(format!("skipped (no audio): {}", skipped.join(", ")));
    }
    Ok(out)
}

/// The named layers (default: every layer of the comp) and their Voice Isolation uids.
fn voice_effects(s: &Session, p: &Value) -> Result<(ItemId, Option<Vec<LayerId>>, Vec<u64>)> {
    let (cid, ids) = match named_layers(s, p)? {
        Some((c, ids)) => (c, Some(ids)),
        None => (comp_id(s, p)?, None),
    };
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let uids = comp
        .layers
        .iter()
        .filter(|l| ids.as_ref().is_none_or(|ids| ids.contains(&l.id)))
        .filter_map(|l| l.props.group("effects"))
        .flat_map(|g| g.groups().filter(|g| g.match_id == audio_voice::ID).map(|g| g.uid).collect::<Vec<_>>())
        .collect();
    Ok((cid, ids, uids))
}

// Restore. Turning it on turns De-ess on too in the same undo step (the plan's
// "De-ess on when Restore is on"); a De-ess changed afterwards stays as it is.
const RESTORE: &str = "audio.isolateVoice.restore";

/// `audio.isolateVoice.restore {comp?, layer, effect (uid), on}`.
fn isolate_restore(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, lid) = layer_p(s, p, RESTORE)?;
    let uid = p.get("effect").and_then(Value::as_u64).ok_or_else(|| bad(RESTORE, "effect: the Voice Isolation instance's uid"))?;
    let on = b_p(p, "on").ok_or_else(|| bad(RESTORE, "on: true or false"))?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let is_voice = comp.layer(lid).and_then(|l| l.props.find_group(uid)).is_some_and(|g| g.match_id == audio_voice::ID);
    if !is_voice {
        return Err(bad(RESTORE, "no Voice Isolation with that uid on the layer"));
    }
    let deess = s.edit("Voice Isolation Restore", None, |proj, _| {
        let l = proj.comp_mut(cid).ok_or(EngineError::NoComp)?.layer_mut(lid).ok_or(EngineError::NoComp)?;
        let g = l.props.find_group_mut(uid).ok_or_else(|| bad(RESTORE, "Voice Isolation is gone"))?;
        if let Some(pr) = g.prop_mut("restore") {
            pr.keys.clear();
            pr.value = effectcraft_project::Value::Enum(u32::from(on));
        }
        if on && let Some(pr) = g.prop_mut("deess") {
            pr.keys.clear();
            pr.value = effectcraft_project::Value::Bool(true);
        }
        Ok(g.prop("deess").is_some_and(|pr| pr.value == effectcraft_project::Value::Bool(true)))
    })?;
    Ok(json!({"layer": lid.0, "effect": uid, "restore": on, "deess": deess}))
}

/// The Effect Controls row that sets `prop` (a uid) on `layer`: a Voice Isolation
/// `restore` there goes through [`RESTORE`] (De-ess follows); anything else `None`.
pub fn restore_action(s: &Session, layer: u64, prop: u64, value: &Value) -> Option<(String, Value)> {
    let (cid, comp) = (s.active_comp_id()?, s.active_comp()?);
    let l = comp.layer(LayerId(layer))?;
    let g = l.props.parent_of(prop).filter(|g| g.match_id == audio_voice::ID)?;
    g.prop("restore").filter(|pr| pr.uid == prop)?;
    let on = value.as_u64().map(|v| v == 1).or_else(|| value.as_bool())?;
    Some((RESTORE.to_string(), json!({"comp": cid.0, "layer": layer, "effect": g.uid, "on": on})))
}

fn isolate_status(s: &mut Session, p: &Value) -> Result<Value> {
    let rate = rate_p(s, p);
    let (cid, ids, _) = voice_effects(s, p)?;
    let rows = pa::status(&s.project, cid, ids.as_deref(), rate, b_p(p, "queue").unwrap_or(false));
    let building = s.tasks.iter().any(|t| t.kind == JOB_KIND);
    let rows: Vec<Value> = rows.iter().filter(|r| r.plan.id == audio_voice::ID).map(status_json).collect();
    Ok(json!({"effects": rows, "building": building, "rate": rate}))
}

fn isolate_cancel(s: &mut Session, p: &Value) -> Result<Value> {
    let (cid, ids, uids) = voice_effects(s, p)?;
    pa::drop_requests(|r| r.comp == cid && uids.contains(&r.effect) && ids.as_ref().is_none_or(|ids| ids.contains(&r.layer)));
    // The build job runs every cached effect's chunks: it stops too (the mixdown asks again for
    // the others).
    let jobs: Vec<String> = s.tasks.iter().filter(|t| t.kind == JOB_KIND).map(|t| format!("task:{}", t.id)).collect();
    let stopped = jobs.iter().fold(false, |a, j| s.cancel_job(j) | a);
    Ok(json!({"cancelled": stopped, "effects": uids}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "audio.isolateVoice",
            "Isolate Voice",
            [],
            None,
            "{comp?, layers?, mode?: fast|best|music, amount?: 0-100, output?: voice|background|both, wait?: bool} → {layers, effects, added, skipped, note?, build}: Voice Isolation on each layer with audio (one undo step; added first among its audio effects, or the existing one updated), then audio.buildCache for them",
            has_audio_layer,
            isolate
        ),
        query!(
            "audio.isolateVoice.status",
            "Voice Isolation Status",
            "{comp?, layers?, rate?, queue?: bool} → audio.cacheStatus's rows of the Voice Isolation effects",
            isolate_status
        ),
        cmd!(
            "audio.isolateVoice.restore",
            "Voice Isolation Restore",
            [],
            None,
            "{comp?, layer, effect (uid), on: bool} → {layer, effect, restore, deess}: Voice Isolation's Restore on or off (one undo step); turning it on turns De-ess on too",
            has_comp,
            isolate_restore
        ),
        cmd!(
            "audio.isolateVoice.cancel",
            "Cancel Voice Isolation",
            [],
            None,
            "{comp?, layers?} → {cancelled, effects}: drops the queued Voice Isolation chunks and stops the build job (finished chunks stay)",
            always,
            isolate_cancel
        ),
        cmd!(
            "audio.buildCache",
            "Process Audio Effects",
            [],
            None,
            "{comp?, layers? (default: every chunk the mixdown is waiting for), effect? (uid), rate? (default the preview rate), wait?: bool} → {chunks, failed: [{layer, effect, chunk, why}]}: renders the processed-audio cache of cached audio effects (background job `audioCache`); edits nothing (no undo step). Naming layers retries their failed chunks",
            always,
            build
        ),
        query!(
            "audio.cacheStatus",
            "Processed Audio Status",
            "{comp?, layers?, rate?, queue?: bool (request the missing chunks)} → {effects: [{comp, layer, effect, effectId, name, mode: source|layer|unsupported, state: ready|building|pending|failed|unsupported, progress, ready, chunks, why?}], building, rate}",
            status
        ),
        cmd!(
            "audio.cancelCache",
            "Cancel Audio Processing",
            [],
            None,
            "{comp?, layers?} → {cancelled}: drops the queued chunks and stops the job (finished chunks stay)",
            always,
            cancel
        ),
    ]
}

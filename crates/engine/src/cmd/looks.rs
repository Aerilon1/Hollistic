//! The looks commands: `effect.applyLook`, `effect.saveLook`,
//! `effect.applyWithLook` and `looks.{list, delete, favourite, rename, import, export}` over the
//! library in [`crate::looks`]. Applying a look sets the effect that is already on the layer (one
//! undo step); the `looks.*` commands touch only the settings store's `looks.json`, not the
//! project, so they make no undo step (like curve presets). No UI here.

use effectcraft_project::{GroupKind, ItemId, LayerId, Uid};
use serde_json::{Value, json};

use super::{CommandSpec, always, bad, has_layers, layer_p, layers_p, str_p};
use crate::looks::{self, Look, LookKind, Source, UserStore};
use crate::{EngineError, Result, Session, cmd, query};

const APPLY: &str = "effect.applyLook";
const SAVE: &str = "effect.saveLook";
const APPLY_WITH: &str = "effect.applyWithLook";

/// The presets folder: `presetsDir` when given, else [`looks::presets_dir`].
fn dir_p(p: &Value) -> Option<String> {
    str_p(p, "presetsDir").map(str::to_string).or_else(looks::presets_dir)
}

fn cfg(s: &Session) -> Option<&dyn crate::config::ConfigStore> {
    s.config.as_deref()
}

/// The single-effect preset files' looks (none without a presets folder).
fn file_looks(s: &Session, p: &Value) -> Vec<Look> {
    dir_p(p).map(|d| looks::preset_file_looks(s.services.as_ref(), &d)).unwrap_or_default()
}

/// The look with `id`: a built-in, a user look or a preset file's.
fn by_id(s: &Session, p: &Value, id: &str) -> Option<Look> {
    if let Some(l) = looks::find_builtin(id) {
        return Some(l.clone());
    }
    if id.starts_with("user/") {
        return looks::read_store(cfg(s)).looks.into_iter().find(|l| l.id == id);
    }
    if id.starts_with("file/") {
        return file_looks(s, p).into_iter().find(|l| l.id == id);
    }
    None
}

/// `look`: an id, or a look object (its JSON form, `presets/looks/README.md`).
fn look_p(s: &Session, p: &Value, c: &str) -> Result<Look> {
    match p.get("look") {
        Some(Value::String(id)) => by_id(s, p, id).ok_or_else(|| bad(c, format!("no look `{id}` (looks.list lists them)"))),
        Some(v @ Value::Object(_)) => Look::from_json(v, Source::User).ok_or_else(|| bad(c, "`look` needs at least an `id` and a `name`")),
        _ => Err(bad(c, "missing `look` (an id from looks.list, or a look object)")),
    }
}

/// The effect look's effect spec.
fn look_spec(look: &Look, c: &str) -> Result<&'static effectcraft_effects::EffectSpec> {
    looks::effect_spec(look, c) // The body moved to `looks` (shared with the preview)
}

/// The effect instance a command targets: `effect` (uid, 1-based index, instance name or effect
/// id), else the selected effect on the layer, else (with `of`) the layer's first instance of
/// effect `of`.
fn instance_p(s: &Session, p: &Value, c: &str, of: Option<&str>) -> Result<(ItemId, LayerId, Uid)> {
    let (cid, lid) = layer_p(s, p, c)?;
    let layer = s.project.comp(cid).and_then(|comp| comp.layer(lid)).ok_or(EngineError::NoComp)?;
    let fx = layer.effects().ok_or_else(|| bad(c, "this layer has no effects"))?;
    let g = match p.get("effect") {
        Some(Value::Number(n)) => {
            let n = n.as_u64().unwrap_or(0);
            fx.groups().find(|g| g.uid == n).or_else(|| usize::try_from(n.saturating_sub(1)).ok().and_then(|i| fx.groups().nth(i)))
        }
        Some(Value::String(name)) => fx.groups().find(|g| &g.name == name || g.match_id == *name),
        _ => s
            .state
            .selected_props
            .iter()
            .find_map(|(l, u)| (*l == lid).then(|| fx.groups().find(|g| g.uid == *u)).flatten())
            .filter(|g| of.is_none_or(|e| g.match_id == e))
            .or_else(|| of.and_then(|e| fx.groups().find(|g| g.match_id == e))),
    }
    .ok_or_else(|| bad(c, "no such effect on the layer"))?;
    Ok((cid, lid, g.uid))
}

/// Put `id` first in the recent list (best effort: nothing without a store or when `looks.json`
/// can't be edited). also for a caption theme applied from the library.
pub(crate) fn touch_recent(s: &Session, id: &str) {
    let Ok(mut store) = looks::store_to_edit(cfg(s), APPLY) else { return };
    store.touch_recent(id);
    if let Err(e) = looks::write_store(cfg(s), APPLY, &store) {
        log::warn!("looks: cannot record the recent look: {e}");
    }
}

/// `effect.applyLook {layer?, effect?, look}`: set the effect instance to the look (one undo
/// step `Apply Look <name>`).
fn apply_look(s: &mut Session, p: &Value) -> Result<Value> {
    let look = look_p(s, p, APPLY)?;
    let spec = look_spec(&look, APPLY)?;
    let (cid, lid, uid) = instance_p(s, p, APPLY, Some(spec.id))?;
    // The checks and the setting are `looks::apply_look`, which the hover preview
    // runs on a clone; an error leaves the project (and the history) as it was.
    let time = s.time_of(cid);
    let applied = s.edit(&format!("Apply Look {}", look.name), None, |proj, _| looks::apply_look(proj, cid, lid, uid, &look, time))?;
    if p.get("look").is_some_and(Value::is_string) {
        touch_recent(s, &look.id);
    }
    Ok(json!({"look": look.id, "layer": lid.0, "effect": uid, "set": applied.set, "skipped": applied.skipped}))
}

/// `effect.saveLook {layer?, effect?, name, tags?}`: the instance's non-context params as a new
/// user look.
fn save_look(s: &mut Session, p: &Value) -> Result<Value> {
    let name = str_p(p, "name").and_then(looks::clean_name).ok_or_else(|| bad(SAVE, "missing `name`"))?;
    let tags: Vec<String> =
        p.get("tags").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).filter_map(looks::clean_name).collect()).unwrap_or_default();
    let (cid, lid, uid) = instance_p(s, p, SAVE, None)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let layer = comp.layer(lid).ok_or(EngineError::NoComp)?;
    let g = layer.effects().and_then(|fx| fx.groups().find(|g| g.uid == uid)).ok_or_else(|| bad(SAVE, "the effect is gone"))?;
    let spec = match &g.kind {
        GroupKind::Effect { effect } => effectcraft_effects::find(effect),
        _ => None,
    }
    .ok_or_else(|| bad(SAVE, "unknown effect"))?;
    let size = effectcraft_render::effect_bounds(&s.project, comp, layer).0;
    let payload = looks::payload_from_group(g, spec, Some(size));
    let mut store = looks::store_to_edit(cfg(s), SAVE)?;
    let name = looks::unique_name(&name, Some(spec.id), &store, None);
    let id = store.new_id();
    store.looks.push(Look {
        id: id.clone(),
        kind: LookKind::EffectLook,
        name: name.clone(),
        tags,
        effect: Some(spec.id.to_string()),
        version: looks::effect_version(spec.id),
        payload,
        source: Source::User,
    });
    looks::write_store(cfg(s), SAVE, &store)?;
    Ok(json!({"id": id, "name": name, "effect": spec.id}))
}

/// `effect.applyWithLook {layers?, look}`: add the look's effect to each layer with the look
/// applied, as one undo step (Effects & Presets' double-click on a look).
fn apply_with_look(s: &mut Session, p: &Value) -> Result<Value> {
    let look = look_p(s, p, APPLY_WITH)?;
    let spec = look_spec(&look, APPLY_WITH)?;
    let (cid, ids) = layers_p(s, p)?;
    if ids.is_empty() {
        return Err(bad(APPLY_WITH, "select the layers to add the look to"));
    }
    let look_param = p.get("look").cloned().unwrap_or(Value::Null);
    let dir = str_p(p, "presetsDir").map(str::to_string);
    super::app_more::grouped(s, &format!("Apply {} ({})", spec.name, look.name), |s| {
        let mut out = vec![];
        for lid in &ids {
            let r = s.execute("effect.apply", json!({"comp": cid.0, "layers": [lid.0], "effect": spec.id}))?;
            let uid = r["effects"].get(0).and_then(Value::as_u64).ok_or_else(|| bad(APPLY_WITH, "the effect couldn't be added"))?;
            let mut q = json!({"comp": cid.0, "layer": lid.0, "effect": uid, "look": look_param});
            if let Some(d) = &dir {
                q["presetsDir"] = json!(d);
            }
            out.push(s.execute(APPLY, q)?);
        }
        Ok(json!({"look": look.id, "applied": out}))
    })
}

/// One row of `looks.list`.
fn row(l: &Look, store: &UserStore) -> Value {
    let mut v = json!({
        "id": l.id,
        "name": l.name,
        "kind": l.kind.as_str(),
        "effect": l.effect,
        "tags": l.tags,
        "favourite": store.favourites.contains(&l.id),
        "source": l.source.as_str(),
        "readOnly": l.source.read_only(),
    });
    if let Source::PresetFile(path) = &l.source {
        v["path"] = json!(path);
    }
    v
}

/// Every look: built-ins, user looks, then the preset files'.
fn all_looks(s: &Session, p: &Value, store: &UserStore) -> Vec<Look> {
    let mut v: Vec<Look> = looks::builtin_looks().to_vec();
    v.extend(store.looks.iter().cloned());
    v.extend(file_looks(s, p));
    v
}

/// `looks.list {kind?, effect?, presetsDir?}`.
fn list(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.list";
    let kind = match str_p(p, "kind") {
        None => None,
        Some(k) => Some(LookKind::parse(k).ok_or_else(|| bad(c, format!("kind `{k}`: effectLook or captionTheme")))?),
    };
    let effect = str_p(p, "effect").map(|e| effectcraft_effects::lookup(e).map(|sp| sp.id.to_string()).unwrap_or_else(|| e.to_string()));
    let store = looks::read_store(cfg(s));
    let rows: Vec<Value> = all_looks(s, p, &store)
        .iter()
        .filter(|l| kind.is_none_or(|k| l.kind == k) && effect.as_ref().is_none_or(|e| l.effect.as_ref() == Some(e)))
        .map(|l| row(l, &store))
        .collect();
    let mut out = json!({"looks": rows, "recent": store.recent, "hoverPreview": store.hover_preview});
    if let Some(why) = looks::store_problem(cfg(s)) {
        out["storeError"] = json!(why);
    }
    Ok(out)
}

fn id_p<'a>(p: &'a Value, c: &str) -> Result<&'a str> {
    str_p(p, "id").ok_or_else(|| bad(c, "missing `id`"))
}

/// Refuse built-in and preset-file looks (read-only).
fn user_only(s: &Session, p: &Value, id: &str, c: &str) -> Result<()> {
    if looks::find_builtin(id).is_some() {
        return Err(bad(c, format!("`{id}` is a built-in look; built-in looks can't be changed (save a copy with effect.saveLook)")));
    }
    if id.starts_with("file/") {
        let at = file_looks(s, p).into_iter().find(|l| l.id == id).and_then(|l| match l.source {
            Source::PresetFile(path) => Some(path),
            _ => None,
        });
        return Err(bad(c, format!("`{id}` comes from a preset file ({}); change the file in the presets folder", at.unwrap_or_else(|| "not found".into()))));
    }
    Ok(())
}

/// `looks.delete {id}`: a user look.
fn delete(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.delete";
    let id = id_p(p, c)?;
    user_only(s, p, id, c)?;
    let mut store = looks::store_to_edit(cfg(s), c)?;
    let n = store.looks.len();
    store.looks.retain(|l| l.id != id);
    if store.looks.len() == n {
        return Err(bad(c, format!("no user look `{id}`")));
    }
    store.forget(id);
    looks::write_store(cfg(s), c, &store)?;
    Ok(json!({"deleted": id}))
}

/// `looks.favourite {id, on}`: any look.
fn favourite(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.favourite";
    let id = id_p(p, c)?.to_string();
    let on = p.get("on").and_then(Value::as_bool).ok_or_else(|| bad(c, "missing `on` (true or false)"))?;
    let mut store = looks::store_to_edit(cfg(s), c)?;
    if on && !all_looks(s, p, &store).iter().any(|l| l.id == id) {
        return Err(bad(c, format!("no look `{id}`")));
    }
    store.favourites.retain(|f| *f != id);
    if on {
        store.favourites.push(id.clone());
    }
    looks::write_store(cfg(s), c, &store)?;
    Ok(json!({"id": id, "favourite": on}))
}

/// `looks.rename {id, name}`: a user look.
fn rename(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.rename";
    let id = id_p(p, c)?.to_string();
    let name = str_p(p, "name").and_then(looks::clean_name).ok_or_else(|| bad(c, "missing `name`"))?;
    user_only(s, p, &id, c)?;
    let mut store = looks::store_to_edit(cfg(s), c)?;
    let effect = store.looks.iter().find(|l| l.id == id).map(|l| l.effect.clone()).ok_or_else(|| bad(c, format!("no user look `{id}`")))?;
    let name = looks::unique_name(&name, effect.as_deref(), &store, Some(&id));
    if let Some(l) = store.looks.iter_mut().find(|l| l.id == id) {
        l.name = name.clone();
    }
    looks::write_store(cfg(s), c, &store)?;
    Ok(json!({"id": id, "name": name}))
}

/// `looks.import {path}`: a single-effect `.ecpreset` as a new user look.
fn import(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.import";
    let path = str_p(p, "path").ok_or_else(|| bad(c, "missing `path` (an .ecpreset)"))?.to_string();
    let bytes = s.services.read_file(&path).map_err(|e| EngineError::Other(format!("cannot read {path}: {e}")))?;
    let doc: Value = serde_json::from_slice(&bytes).map_err(|e| bad(c, format!("not a preset: {e}")))?;
    let stem = looks::file_look_id(&path).trim_start_matches("file/").to_string();
    let mut look = looks::look_from_preset(&doc, "", &stem, Source::User).map_err(|why| bad(c, format!("{path}: {why}")))?;
    look_spec(&look, c)?;
    let mut store = looks::store_to_edit(cfg(s), c)?;
    look.id = store.new_id();
    look.name = looks::unique_name(&look.name, look.effect.as_deref(), &store, None);
    let out = json!({"id": look.id, "name": look.name, "effect": look.effect});
    store.looks.push(look);
    looks::write_store(cfg(s), c, &store)?;
    Ok(out)
}

/// `looks.export {id, path}`: the look as an `.ecpreset` holding its effect group (so
/// `anim.applyPreset` adds it) and the look itself (so `looks.import` reads it back unchanged).
fn export(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.export";
    let id = id_p(p, c)?;
    let path = str_p(p, "path").ok_or_else(|| bad(c, "missing `path` (.ecpreset)"))?.to_string();
    let look = by_id(s, p, id).ok_or_else(|| bad(c, format!("no look `{id}`")))?;
    let spec = look_spec(&look, c)?;
    let group = looks::group_for_export(spec, &look);
    let doc = json!({
        looks::PRESET_TAG: 1,
        "name": look.name,
        "properties": [],
        "effects": [serde_json::to_value(&group).map_err(|e| EngineError::Other(format!("looks: {e}")))?],
        looks::PRESET_LOOK_KEY: look.to_json(),
    });
    let text = serde_json::to_string_pretty(&doc).map_err(|e| EngineError::Other(format!("looks: {e}")))?;
    s.services.write_file(&path, text.as_bytes()).map_err(|e| EngineError::Other(format!("cannot write {path}: {e}")))?;
    Ok(json!({"id": look.id, "path": path}))
}

/// `looks.setOption {hoverPreview}`: the Look browser's options in `looks.json`.
fn set_option(s: &mut Session, p: &Value) -> Result<Value> {
    let c = "looks.setOption";
    let on = p.get("hoverPreview").map(|v| v.as_bool().ok_or_else(|| bad(c, "hoverPreview: true or false"))).transpose()?;
    let mut store = looks::store_to_edit(cfg(s), c)?;
    if let Some(on) = on {
        store.hover_preview = on;
    }
    looks::write_store(cfg(s), c, &store)?;
    Ok(json!({"hoverPreview": store.hover_preview}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "effect.applyLook",
            "Apply Look",
            [],
            None,
            "{layer?, effect?: uid|index|name (default: the selected effect, else the layer's first instance of the look's effect), look: id|look object, presetsDir?} → {look, layer, effect, set, skipped}. Sets the existing effect: every other non-context param back to its default, then the look's values (layer, mask, path and hidden params are kept); one undo step",
            has_layers,
            apply_look
        ),
        cmd!(
            "effect.saveLook",
            "Save Look...",
            [],
            None,
            "{layer?, effect?: uid|index|name (default: the selected effect), name, tags?: [string]} → {id, name, effect}. Saves the effect's non-context params as a user look (looks.json; no undo step)",
            has_layers,
            save_look
        ),
        cmd!(
            "effect.applyWithLook",
            "Apply Effect with Look",
            [],
            None,
            "{layers?, look: id|look object, presetsDir?} → {look, applied}. Adds the look's effect to each layer and applies the look, as one undo step",
            has_layers,
            apply_with_look
        ),
        query!(
            "looks.list",
            "List Looks",
            "{kind?: effectLook|captionTheme, effect?: id|name, presetsDir?} → {looks: [{id, name, kind, effect, tags, favourite, source: builtIn|user|presetFile, readOnly, path?}], recent: [id], storeError?}",
            list
        ),
        cmd!("looks.delete", "Delete Look", [], None, "{id, presetsDir?} — a user look (built-ins and preset files are read-only)", always, delete),
        cmd!("looks.favourite", "Favourite Look", [], None, "{id, on: bool, presetsDir?}", always, favourite),
        cmd!(
            "looks.setOption",
            "Set Look Browser Option",
            [],
            None,
            "{hoverPreview?: bool} → {hoverPreview}. The Look browser's options in looks.json (hoverPreview: hovering a look shows it in the viewer, on by default); no undo step",
            always,
            set_option
        ),
        cmd!("looks.rename", "Rename Look", [], None, "{id, name, presetsDir?} — a user look", always, rename),
        cmd!("looks.import", "Import Look...", [], None, "{path (.ecpreset holding one effect)} → {id, name, effect}", always, import),
        cmd!("looks.export", "Export Look...", [], None, "{id, path (.ecpreset), presetsDir?} → {id, path}", always, export),
    ]
}

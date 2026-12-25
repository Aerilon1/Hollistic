//! The caption theme library: `captions.{themes, saveTheme, deleteTheme,
//! importThemes, exportThemes, setTheme, updateTheme}` and the copy-in `captions.applyTheme` uses.
//!
//! Library themes are looks of kind `captionTheme` in the looks store (`crate::looks`): the
//! twelve built-ins (`presets/looks/caption_themes.json`) and the user's (`looks.json`, ids
//! `user/<n>`). A track keeps its themes **by value** (`CaptionTrack::themes`), so a project
//! renders the same where the library differs: applying a library theme copies it into the track
//! (`library_id` = its id, `modified` = false) in the same undo step as the assignment, and the
//! copy is edited from then on (`modified`). The store itself is not part of the project, so
//! saving / deleting / importing a library theme makes no undo step of its own.

use effectcraft_project::ItemId;
use effectcraft_project::caption_theme::CaptionTheme;
use effectcraft_project::captions::CaptionTrack;
use serde_json::{Map, Value, json};

use effectcraft_captions::theme_edit::{edited_name, fork_key, free_key, merge_patch, schema, unknown_key};
// Thin commands — `captions.generate` puts the chosen theme on its track through here.
use super::{caps, has_captions, quiet, quiet_merge, track_id, track_mut};
use crate::commands::{CommandSpec, always, bad, comp_id, merge_p, str_p};
use crate::looks::{self, Look, LookKind, Source};
use crate::{EngineError, Result, Session, cmd, query};
pub(super) use effectcraft_captions::theme_edit::put_track_theme;

/// The most themes one import file may hold.
const MAX_IMPORT: usize = 500;

/// The theme fields `captions.setTheme` takes. `libraryId` and `modified` are the library's; `past`
/// overlaps `animation.past` and is not
/// offered here: past words are `animation: {past: …}`.
const THEME_FIELDS: &[&str] = &["name", "text", "fill", "stroke", "shadow", "glow", "background", "active", "future", "emphasis", "animation", "layout"];

fn cfg(s: &Session) -> Option<&dyn crate::config::ConfigStore> {
    s.config.as_deref()
}

fn track_of<'a>(s: &'a Session, cid: ItemId, id: u64, cmd: &str) -> Result<&'a CaptionTrack> {
    caps(&s.project, cid).and_then(|c| c.track(id)).ok_or_else(|| bad(cmd, format!("no caption track {id}")))
}

/// The key of the track's theme a command works on: `theme`, else the track's own.
fn key_p(p: &Value, t: &CaptionTrack, cmd: &str) -> Result<String> {
    let key = str_p(p, "theme").map(str::to_string).unwrap_or_else(|| t.theme.clone());
    if t.themes.contains_key(&key) { Ok(key) } else { Err(bad(cmd, format!("the track has no theme `{key}` (captions.themes lists them)"))) }
}

fn tags_p(p: &Value) -> Vec<String> {
    p.get("tags").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).filter_map(looks::clean_name).collect()).unwrap_or_default()
}

// ---------------------------------------------------------------- copy-in

/// The track's copy of a library theme: the theme by value, `library_id` = the look's id, not modified.
fn copy_of(look: &Look, cmd: &str) -> Result<CaptionTheme> {
    let mut t = look.caption_theme().map_err(|why| bad(cmd, why))?;
    t.library_id = Some(look.id.clone());
    t.modified = false;
    Ok(t)
}

/// What `captions.applyTheme` does with a theme `id` that isn't a key of the track's themes: the
/// key to use and, unless the track already holds a copy of that library theme (its local edits
/// stay; `updateTheme` re-copies), the copy to insert under it. A key held by another theme gets
/// a suffix.
pub(super) fn resolve(s: &Session, t: &CaptionTrack, id: &str, cmd: &str) -> Result<(String, Option<CaptionTheme>)> {
    let Some(look) = looks::find_caption_theme(cfg(s), id) else {
        return Err(bad(cmd, format!("the track has no theme `{id}` and the library has none (captions.themes lists both)")));
    };
    if let Some(k) = t.themes.iter().find(|(_, x)| x.library_id.as_deref() == Some(id)).map(|(k, _)| k.clone()) {
        return Ok((k, None));
    }
    Ok((free_key(t, id), Some(copy_of(&look, cmd)?)))
}

// ---------------------------------------------------------------- captions.themes

fn library_row(l: &Look, favourites: &[String]) -> Value {
    json!({
        "id": l.id,
        "name": l.name,
        "tags": l.tags,
        "source": l.source.as_str(),
        "readOnly": l.source.read_only(),
        "favourite": favourites.contains(&l.id),
    })
}

/// `captions.themes {comp?, track?}`: the library's themes (`looks.list {kind: captionTheme}`'s
/// rows) and the track's own, with where each came from and whether it was edited.
fn themes(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.themes";
    let store = looks::read_store(cfg(s));
    let library: Vec<Value> = looks::caption_theme_looks(cfg(s)).iter().map(|l| library_row(l, &store.favourites)).collect();
    let mut out = json!({"library": library, "track": null});
    if let Some(why) = looks::store_problem(cfg(s)) {
        out["storeError"] = json!(why);
    }
    let Ok(cid) = comp_id(s, p) else { return Ok(out) };
    if !caps(&s.project, cid).is_some_and(|c| !c.tracks.is_empty()) {
        return Ok(out);
    }
    let id = track_id(s, p, cid, CMD)?;
    let t = track_of(s, cid, id, CMD)?;
    let rows: Vec<Value> = t
        .themes
        .iter()
        .map(|(key, th)| {
            json!({
                "key": key,
                "name": th.name,
                "libraryId": th.library_id,
                "modified": th.modified,
                "current": *key == t.theme,
                "inLibrary": th.library_id.as_deref().is_some_and(|l| library.iter().any(|r| r["id"] == l)),
            })
        })
        .collect();
    out["track"] = json!({"id": id, "theme": t.theme, "themes": rows});
    Ok(out)
}

// ---------------------------------------------------------------- save / delete

/// `captions.saveTheme {comp?, track?, theme?, name, tags?}`: the track's theme as a new user
/// theme; the track's copy then belongs to it (`library_id`), unmodified. One undo step for the
/// track; the library entry is outside the project.
fn save_theme(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.saveTheme";
    let name = str_p(p, "name").and_then(looks::clean_name).ok_or_else(|| bad(CMD, "missing `name`"))?;
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    let t = track_of(s, cid, tid, CMD)?;
    let key = key_p(p, t, CMD)?;
    let theme = t.themes.get(&key).cloned().ok_or(EngineError::NoComp)?;
    looks::validate_theme(&theme).map_err(|why| bad(CMD, why))?;
    let mut store = looks::store_to_edit(cfg(s), CMD)?;
    let name = looks::unique_name(&name, None, &store, None);
    let id = store.new_id();
    store.looks.push(looks::theme_look(&id, &name, tags_p(p), &theme).map_err(|why| bad(CMD, why))?);
    looks::write_store(cfg(s), CMD, &store)?;
    adopt(s, cid, tid, &key, &id, &name)?;
    Ok(json!({"id": id, "name": name, "theme": key}))
}

/// The track's theme `key` now belongs to user theme `id` (unmodified), one undo step.
fn adopt(s: &mut Session, cid: ItemId, tid: u64, key: &str, id: &str, name: &str) -> Result<()> {
    quiet(s, "Save Caption Theme", |proj, _| {
        if let Some(th) = track_mut(proj, cid, tid)?.themes.get_mut(key) {
            th.library_id = Some(id.to_string());
            th.modified = false;
            th.name = name.to_string();
        }
        Ok(())
    })
}

/// `captions.deleteTheme {id}`: a user theme (built-ins are read-only). Tracks keep their copies;
/// `updateTheme` from the library then says it is gone.
fn delete_theme(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.deleteTheme";
    let id = str_p(p, "id").ok_or_else(|| bad(CMD, "missing `id`"))?;
    if looks::find_builtin(id).is_some() {
        return Err(bad(CMD, format!("`{id}` is a built-in theme; built-in themes can't be deleted (save a copy with captions.saveTheme)")));
    }
    let mut store = looks::store_to_edit(cfg(s), CMD)?;
    let at =
        store.looks.iter().position(|l| l.id == id && l.kind == LookKind::CaptionTheme).ok_or_else(|| bad(CMD, format!("no user caption theme `{id}`")))?;
    store.looks.remove(at);
    store.forget(id);
    looks::write_store(cfg(s), CMD, &store)?;
    Ok(json!({"deleted": id}))
}

// ---------------------------------------------------------------- import / export

/// `captions.exportThemes {path, ids?}`: themes (default: all the user's) as a JSON list.
fn export_themes(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.exportThemes";
    let path = str_p(p, "path").ok_or_else(|| bad(CMD, "missing `path` (a .json file)"))?.to_string();
    let chosen: Vec<Look> = match p.get("ids") {
        None | Some(Value::Null) => looks::caption_theme_looks(cfg(s)).into_iter().filter(|l| l.source == Source::User).collect(),
        Some(Value::Array(ids)) => {
            let mut v = vec![];
            for id in ids.iter().filter_map(Value::as_str) {
                v.push(looks::find_caption_theme(cfg(s), id).ok_or_else(|| bad(CMD, format!("no caption theme `{id}`")))?);
            }
            v
        }
        Some(_) => return Err(bad(CMD, "ids: a list of theme ids (captions.themes lists them)")),
    };
    if chosen.is_empty() {
        return Err(bad(CMD, "there are no themes to export (you have none of your own; pass `ids` to export built-in ones)"));
    }
    let list: Vec<Value> = chosen.iter().map(|l| json!({"name": l.name, "tags": l.tags, "theme": l.payload["theme"]})).collect();
    let doc = json!({ looks::THEMES_TAG: 1, "themes": list });
    let text = serde_json::to_string_pretty(&doc).map_err(|e| EngineError::Other(format!("captions: {e}")))?;
    s.services.write_file(&path, text.as_bytes()).map_err(|e| EngineError::Other(format!("cannot write {path}: {e}")))?;
    Ok(json!({"path": path, "count": chosen.len()}))
}

/// `captions.importThemes {path}`: a themes file (`exportThemes`') as new user themes (new ids; a
/// name already taken gets a number). Entries that aren't themes are reported under `skipped`.
fn import_themes(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.importThemes";
    let path = str_p(p, "path").ok_or_else(|| bad(CMD, "missing `path` (a themes .json file)"))?.to_string();
    let bytes = s.services.read_file(&path).map_err(|e| EngineError::Other(format!("cannot read {path}: {e}")))?;
    let doc: Value = serde_json::from_slice(&bytes).map_err(|e| bad(CMD, format!("{path} is not JSON: {e}")))?;
    let list = match &doc {
        Value::Array(a) => a.as_slice(),
        Value::Object(_) => doc["themes"].as_array().map(Vec::as_slice).ok_or_else(|| bad(CMD, format!("{path} has no `themes` list")))?,
        _ => return Err(bad(CMD, format!("{path} is not a themes file"))),
    };
    if list.len() > MAX_IMPORT {
        return Err(bad(CMD, format!("{path} holds {} themes; at most {MAX_IMPORT}", list.len())));
    }
    let mut store = looks::store_to_edit(cfg(s), CMD)?;
    let (mut imported, mut skipped) = (vec![], vec![]);
    for (i, item) in list.iter().enumerate() {
        let built = (|| -> std::result::Result<(String, Vec<String>, CaptionTheme), String> {
            let v = item.get("theme").filter(|v| v.is_object()).ok_or("no `theme`")?;
            let mut th: CaptionTheme = serde_json::from_value(v.clone()).map_err(|e| e.to_string())?;
            th.migrate_past();
            looks::validate_theme(&th)?;
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .and_then(looks::clean_name)
                .or_else(|| looks::clean_name(&th.name))
                .unwrap_or_else(|| "Imported".into());
            th.name = name.clone();
            let tags = item
                .get("tags")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_str).filter_map(looks::clean_name).collect())
                .unwrap_or_default();
            Ok((name, tags, th))
        })();
        match built {
            Ok((name, tags, th)) => {
                let name = looks::unique_name(&name, None, &store, None);
                let id = store.new_id();
                match looks::theme_look(&id, &name, tags, &th) {
                    Ok(l) => {
                        store.looks.push(l);
                        imported.push(json!({"id": id, "name": name}));
                    }
                    Err(why) => skipped.push(json!({"index": i, "why": why})),
                }
            }
            Err(why) => skipped.push(json!({"index": i, "why": why})),
        }
    }
    if imported.is_empty() {
        let why = skipped.first().map(|v| v["why"].as_str().unwrap_or("").to_string()).unwrap_or_else(|| "the list is empty".into());
        return Err(bad(CMD, format!("{path}: no theme could be imported ({why})")));
    }
    looks::write_store(cfg(s), CMD, &store)?;
    Ok(json!({"imported": imported, "skipped": skipped}))
}

// ---------------------------------------------------------------- captions.setTheme

/// `theme` with `patch` (theme fields; objects merge, `fill` is replaced whole) applied; the
/// library link (`libraryId`, `modified`) is not the patch's to change.
fn patched(theme: &CaptionTheme, patch: &Map<String, Value>, cmd: &str) -> Result<CaptionTheme> {
    let mut v = serde_json::to_value(theme).map_err(|e| bad(cmd, e.to_string()))?;
    let Some(o) = v.as_object_mut() else { return Err(bad(cmd, "the theme isn't an object")) };
    for (k, pv) in patch {
        if pv.is_null() {
            o.remove(k);
        } else if k == "fill" || !pv.is_object() {
            o.insert(k.clone(), pv.clone());
        } else {
            merge_patch(o.entry(k.clone()).or_insert(Value::Null), pv);
        }
    }
    let mut t: CaptionTheme = serde_json::from_value(v).map_err(|e| bad(cmd, format!("not a theme: {e}")))?;
    looks::validate_theme(&t).map_err(|why| bad(cmd, why))?;
    // The old one-preset view and In / Out stay in step whichever side the patch edited.
    let old_page = theme.animation.page;
    if t.animation.page != old_page {
        let page = t.animation.page;
        t.animation.page = old_page;
        t.animation.apply_legacy(page);
    } else {
        let (i, o) = (t.animation.page_in, t.animation.page_out);
        t.animation.set_in_out(Some(i), Some(o));
    }
    t.library_id = theme.library_id.clone();
    t.modified = theme.modified;
    Ok(t)
}

/// `captions.setTheme {comp?, track?, theme?, <theme fields>, merge?}`: edits a theme of the track
/// (default: the track's own) with a merge patch; a library theme is then marked `modified`.
fn set_theme(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.setTheme";
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    let patch: Map<String, Value> = THEME_FIELDS.iter().filter_map(|k| p.get(*k).map(|v| ((*k).to_string(), v.clone()))).collect();
    if patch.is_empty() {
        return Err(bad(CMD, format!("give at least one theme field to change: {}", THEME_FIELDS.join(", "))));
    }
    let t = track_of(s, cid, tid, CMD)?;
    let key = key_p(p, t, CMD)?;
    let before = t.themes.get(&key).cloned().ok_or(EngineError::NoComp)?;
    let new = patched(&before, &patch, CMD)?;
    if new == before {
        return Ok(json!({"track": tid, "theme": key, "changed": false, "modified": before.modified}));
    }
    let modified = quiet_merge(s, "Caption Theme", merge_p(p), |proj, _| {
        let th = track_mut(proj, cid, tid)?.themes.get_mut(&key).ok_or(EngineError::NoComp)?;
        *th = new;
        th.touched(&before);
        Ok(th.modified)
    })?;
    Ok(json!({"track": tid, "theme": key, "changed": true, "modified": modified}))
}

// ---------------------------------------------------------------- captions.updateTheme

/// `captions.updateTheme {comp?, track?, theme?, from: library | track, name?}`: `from: "library"`
/// re-copies the library theme over the track's copy (local edits are discarded); `from: "track"`
/// writes the track's copy back to its user theme, or, for a built-in (read-only), a copy that
/// never came from the library or a deleted one, to a new user theme the copy then belongs to.
fn update_theme(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "captions.updateTheme";
    let from = str_p(p, "from").ok_or_else(|| bad(CMD, "missing `from` (\"library\": update the track's copy; \"track\": save it to the library)"))?;
    let cid = comp_id(s, p)?;
    let tid = track_id(s, p, cid, CMD)?;
    let t = track_of(s, cid, tid, CMD)?;
    let key = key_p(p, t, CMD)?;
    let theme = t.themes.get(&key).cloned().ok_or(EngineError::NoComp)?;
    match from {
        "library" => {
            let id = theme.library_id.clone().ok_or_else(|| bad(CMD, format!("theme `{key}` didn't come from the library (captions.saveTheme saves it)")))?;
            let look = looks::find_caption_theme(cfg(s), &id).ok_or_else(|| {
                bad(CMD, format!("the library no longer has `{id}`; the track keeps its copy (captions.updateTheme from \"track\" saves it again)"))
            })?;
            let fresh = copy_of(&look, CMD)?;
            quiet(s, "Update Caption Theme from Library", |proj, _| {
                track_mut(proj, cid, tid)?.themes.insert(key.clone(), fresh);
                Ok(())
            })?;
            Ok(json!({"track": tid, "theme": key, "libraryId": id, "updated": true}))
        }
        "track" => {
            looks::validate_theme(&theme).map_err(|why| bad(CMD, why))?;
            let mut store = looks::store_to_edit(cfg(s), CMD)?;
            let own = theme.library_id.as_deref().and_then(|id| store.looks.iter().position(|l| l.id == id && l.kind == LookKind::CaptionTheme));
            let (id, name, created) = match own {
                Some(at) => {
                    let old = store.looks[at].clone();
                    store.looks[at] = looks::theme_look(&old.id, &old.name, old.tags.clone(), &theme).map_err(|why| bad(CMD, why))?;
                    (old.id, old.name, false)
                }
                None => {
                    let base =
                        str_p(p, "name").and_then(looks::clean_name).or_else(|| looks::clean_name(&theme.name)).unwrap_or_else(|| "Caption Theme".into());
                    let name = looks::unique_name(&base, None, &store, None);
                    let id = store.new_id();
                    store.looks.push(looks::theme_look(&id, &name, vec![], &theme).map_err(|why| bad(CMD, why))?);
                    (id, name, true)
                }
            };
            looks::write_store(cfg(s), CMD, &store)?;
            adopt(s, cid, tid, &key, &id, &name)?;
            Ok(json!({"track": tid, "theme": key, "libraryId": id, "name": name, "created": created}))
        }
        other => Err(bad(CMD, format!("from: \"library\" or \"track\", not `{other}`"))),
    }
}

// ---------------------------------------------------------------- captions.editTheme

/// `patch` names theme fields only (the library link, `libraryId` / `modified`, isn't a patch's).
fn check_patch(patch: &Map<String, Value>, cmd: &str) -> Result<()> {
    if patch.is_empty() {
        return Err(bad(cmd, format!("`patch` is empty: give theme fields ({})", THEME_FIELDS.join(", "))));
    }
    if let Some(k) = patch.keys().find(|k| !THEME_FIELDS.contains(&k.as_str())) {
        return Err(bad(cmd, format!("patch: unknown key `{k}` (theme fields: {})", THEME_FIELDS.join(", "))));
    }
    match unknown_key(patch, &schema(), "") {
        Some(k) => Err(bad(cmd, format!("patch: unknown key `{k}` (captions.info lists a theme's fields)"))),
        None => Ok(()),
    }
}

/// What a selection's edit does to one theme it holds.
enum Change {
    /// Only the selection has it: edited in place.
    InPlace(CaptionTheme),
    /// Words outside the selection (or the track, or a rule) have it too: a copy under this key,
    /// edited, that the selection is marked with.
    Fork(String, CaptionTheme),
}

/// `captions.editTheme {comp?, track?, target, patch, merge?}` (edits the theme of
/// what the Style tab applies to. `target: "track"` edits the track's theme (a library theme
/// becomes `modified`); `{layers}` / `{words}` (as `captions.applyTheme` takes them) edits the
/// theme each selected word has: one only the selection has is edited in place, one shared with
/// words outside it (or the track's own, or a rule's) is first copied (`<theme>-<n>`, "<Name>
/// (edited)") and the selection marked with the copy. `patch` is a merge patch of the theme's JSON
/// (objects merge, `fill` is replaced whole, unknown keys are refused). One undo step; `merge` folds
/// a drag's steps into it.
fn edit_theme(s: &mut Session, p: &Value) -> Result<Value> {
    use super::{ThemeTarget, put_mark, theme_target};
    use effectcraft_captions::sync as csync;
    use effectcraft_project::caption_theme::{Scope, ThemeMark, ThemeRef};
    use effectcraft_project::captions::BlockKey;
    use effectcraft_time::Tick;
    const CMD: &str = "captions.editTheme";
    let cid = comp_id(s, p)?;
    let target = theme_target(CMD, p)?;
    let patch = p.get("patch").and_then(Value::as_object).cloned().ok_or_else(|| bad(CMD, "missing `patch` (an object of theme fields)"))?;
    check_patch(&patch, CMD)?;
    let comp = s.project.comp(cid).ok_or(EngineError::NoComp)?;
    let tid = match &target {
        ThemeTarget::Layers(ids) => ids
            .iter()
            .find_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref()).map(|m| m.track))
            .ok_or_else(|| bad(CMD, "target.layers: no caption among them"))?,
        _ => track_id(s, p, cid, CMD)?,
    };
    let t = track_of(s, cid, tid, CMD)?;
    if matches!(target, ThemeTarget::Track) {
        let key = t.theme.clone();
        let before = t.track_theme().clone();
        let new = patched(&before, &patch, CMD)?;
        if new == before {
            return Ok(json!({"track": tid, "theme": key, "themes": [key], "forked": false, "marks": 0, "changed": false}));
        }
        quiet_merge(s, "Caption Theme", merge_p(p), |proj, _| {
            let th = track_mut(proj, cid, tid)?.track_theme_mut();
            *th = new;
            th.touched(&before);
            Ok(())
        })?;
        return Ok(json!({"track": tid, "theme": key, "themes": [key], "forked": false, "marks": 0, "changed": true}));
    }
    // The selection's words, block by block: (block index, its theme, first and last word's media).
    let keys: Vec<BlockKey> = match &target {
        ThemeTarget::Layers(ids) => {
            ids.iter().filter_map(|id| comp.layer(*id).and_then(|l| l.caption.as_ref()).filter(|m| m.track == tid).map(|m| m.key)).collect()
        }
        _ => vec![],
    };
    let ms = Tick::from_seconds_f64(0.001);
    let picked = |b: &csync::Spec, media: Tick| match &target {
        ThemeTarget::Words(spans) => spans.iter().any(|(src, a, z)| *src == b.source && media >= *a - ms && media <= *z + ms),
        _ => keys.contains(&b.key),
    };
    let plan = csync::plan(&s.project, comp, t);
    let mut chosen: Vec<(usize, String, Tick, Tick)> = vec![];
    let mut outside: std::collections::BTreeSet<&str> = Default::default();
    for (i, b) in plan.iter().enumerate() {
        let mut span: Option<(Tick, Tick)> = None;
        for w in &b.tokens {
            if picked(b, w.media) {
                // To the token's last word (a joined "$5." is two).
                span = Some(span.map_or((w.media, w.media_last), |(a, z)| (a.min(w.media), z.max(w.media_last))));
            } else {
                outside.insert(b.theme.as_str());
            }
        }
        if let Some((a, z)) = span {
            chosen.push((i, b.theme.clone(), a, z));
        }
    }
    if chosen.is_empty() {
        return Err(bad(CMD, "the selection has no words of this track"));
    }
    let shared = |th: &str| th == t.theme || t.auto_rules.iter().any(|r| r.theme.as_deref() == Some(th)) || outside.contains(th);
    let mut changes: std::collections::BTreeMap<String, Change> = Default::default();
    let mut taken: std::collections::BTreeSet<String> = Default::default();
    for (_, th, _, _) in &chosen {
        if changes.contains_key(th) {
            continue;
        }
        let base = t.theme_of(th).clone();
        let change = if shared(th) {
            let key = fork_key(t, &taken, th);
            taken.insert(key.clone());
            let mut copy = base;
            copy.name = edited_name(&copy.name);
            copy.library_id = None;
            copy.modified = false;
            Change::Fork(key, patched(&copy, &patch, CMD)?)
        } else {
            Change::InPlace(patched(&base, &patch, CMD)?)
        };
        changes.insert(th.clone(), change);
    }
    if changes.iter().all(|(k, c)| matches!(c, Change::InPlace(n) if n == t.theme_of(k))) {
        let themes: Vec<&String> = changes.keys().collect();
        return Ok(json!({"track": tid, "theme": themes.first(), "themes": themes, "forked": false, "marks": 0, "changed": false}));
    }
    // A mark per run of neighbouring captions from one source that get the same copy.
    let scope = if matches!(target, ThemeTarget::Words(_)) { Scope::Words } else { Scope::Caption };
    let mut marks: Vec<(usize, ThemeMark)> = vec![];
    for (i, th, a, z) in &chosen {
        let Some(Change::Fork(key, _)) = changes.get(th) else { continue };
        let Some(b) = plan.get(*i) else { continue };
        match marks.last_mut() {
            Some((last, m)) if *last + 1 == *i && m.source == b.source && m.theme == ThemeRef::Id(key.clone()) => {
                (*last, m.to) = (*i, *z);
            }
            _ => marks.push((*i, ThemeMark { source: b.source, from: *a, to: *z, theme: ThemeRef::Id(key.clone()), scope })),
        }
    }
    let result: Vec<String> =
        chosen.iter().filter_map(|(_, th, _, _)| changes.get(th).map(|c| if let Change::Fork(k, _) = c { k.clone() } else { th.clone() })).collect();
    let mut themes: Vec<String> = vec![];
    for k in result {
        if !themes.contains(&k) {
            themes.push(k);
        }
    }
    let forked = changes.values().any(|c| matches!(c, Change::Fork(..)));
    let n = marks.len();
    quiet_merge(s, "Caption Theme", merge_p(p), |proj, _| {
        let t = track_mut(proj, cid, tid)?;
        for (key, change) in changes {
            match change {
                Change::Fork(fork, theme) => {
                    t.themes.insert(fork, theme);
                }
                Change::InPlace(theme) => {
                    if let Some(th) = t.themes.get_mut(&key) {
                        let before = th.clone();
                        *th = theme;
                        th.touched(&before);
                    }
                }
            }
        }
        marks.into_iter().for_each(|(_, m)| put_mark(t, m));
        Ok(())
    })?;
    Ok(json!({"track": tid, "theme": themes.first(), "themes": themes, "forked": forked, "marks": n, "changed": true}))
}

/// The library's copy of theme `id`, if the library has one.
pub(super) fn library_copy(s: &Session, id: &str, cmd: &str) -> Result<Option<CaptionTheme>> {
    looks::find_caption_theme(cfg(s), id).map(|l| copy_of(&l, cmd)).transpose()
}

pub(super) fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "captions.editTheme",
            "Edit Caption Theme",
            [],
            None,
            "{comp?, track?, target: \"track\" | {layers: [..]} | {words: {source | item, from, to} | [..]}, patch: {text?, fill?, stroke?, shadow?, glow?, background?, active?, future?, emphasis?, animation?, layout?, name?}, merge?} → {track, theme, themes, forked, marks, changed}. Edits the theme of what the Captions panel's Style tab applies to: the track's theme, or the theme the selected captions / words have (a theme shared with captions outside the selection is first copied as \"<Name> (edited)\" and the selection marked with the copy). A merge patch of the theme's JSON (objects merge, fill is replaced whole, unknown keys are refused); one undo step",
            has_captions,
            edit_theme
        ),
        query!(
            "captions.themes",
            "Caption Themes",
            "{comp?, track?} → {library: [{id, name, tags, source: builtIn|user, readOnly, favourite}], track: null | {id, theme, themes: [{key, name, libraryId, modified, current, inLibrary}]}, storeError?}",
            themes
        ),
        cmd!(
            "captions.saveTheme",
            "Save Caption Theme...",
            [],
            None,
            "{comp?, track?, theme?: key of the track's themes (default the track's own), name, tags?: [string]} → {id, name, theme}. Saves it as a new user theme; the track's copy then belongs to it (libraryId), unmodified",
            has_captions,
            save_theme
        ),
        cmd!("captions.deleteTheme", "Delete Caption Theme", [], None, "{id} — a user theme (built-in themes are read-only)", always, delete_theme),
        cmd!(
            "captions.importThemes",
            "Import Caption Themes...",
            [],
            None,
            "{path (a themes .json file)} → {imported: [{id, name}], skipped: [{index, why}]}. New user themes",
            always,
            import_themes
        ),
        cmd!(
            "captions.exportThemes",
            "Export Caption Themes...",
            [],
            None,
            "{path (.json), ids?: [theme id] (default all the user's themes)} → {path, count}",
            always,
            export_themes
        ),
        cmd!(
            "captions.setTheme",
            "Caption Theme",
            [],
            None,
            "{comp?, track?, theme?: key of the track's themes (default the track's own), name?, text?, fill?, stroke?, shadow?, glow?, background?, active?, future?, emphasis?, animation?, layout?} → {track, theme, changed, modified}. A merge patch of the theme's JSON (see captions.info themes): objects merge, null removes a key, fill is replaced whole; a library theme becomes modified. `merge` folds slider steps into one undo step. Also text.smallCaps (bool) and layout.placement.hAnchor (left|centre|right); past words are animation.past",
            has_captions,
            set_theme
        ),
        cmd!(
            "captions.updateTheme",
            "Update Caption Theme",
            [],
            None,
            "{comp?, track?, theme?: key of the track's themes (default the track's own), from: library | track, name?} → {track, theme, libraryId}. library: re-copy the library theme over the track's copy (local edits are lost); track: save the copy to the library (a user theme is overwritten; a built-in's or a new one becomes a new user theme called `name`)",
            has_captions,
            update_theme
        ),
    ]
}

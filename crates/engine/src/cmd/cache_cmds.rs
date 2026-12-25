//! The disk caches as commands: `cache.status`, `cache.purge`, `cache.setLimits`,
//! `cache.openFolder`. They read and change what `cache_budget` manages; the AI Engine ▸
//! Storage tab and Edit ▸ Purge ▸ AI Caches... dispatch these. None of them edits the project (no
//! undo step), like `prefs.set`.

use effectcraft_cachestore::kind::{GIB, MIB};
use effectcraft_cachestore::space::format_gb;
use effectcraft_cachestore::{CONFIG_FILE, CacheConfig, Kind};
use serde_json::{Map, Value, json};

use super::layer_menu::file_url;
use super::{CommandSpec, always, bad};
use crate::{EngineError, Result, Session, cache_budget, cmd, query};

/// `1..=100000`, the range of Settings ▸ Disk ▸ Maximum Disk Cache Size.
const TOTAL_GB: std::ops::RangeInclusive<f64> = 1.0..=100_000.0;

/// `12.3 GB`, `450 MB`, `8 KB`, `0 B` (what a toast says was purged).
fn human(bytes: u64) -> String {
    match bytes {
        b if b >= GIB => format_gb(b),
        b if b >= MIB => format!("{} MB", b / MIB),
        b if b >= 1024 => format!("{} KB", b / 1024),
        b => format!("{b} B"),
    }
}

fn kind_ids() -> String {
    Kind::ALL.iter().map(|k| k.id()).collect::<Vec<_>>().join(", ")
}

/// `kind`: `all` (or missing) is `None`, else one kind's id.
fn kind_p(cmd: &str, p: &Value) -> Result<Option<Kind>> {
    let Some(v) = p.get("kind").filter(|v| !v.is_null()) else { return Ok(None) };
    let id = v.as_str().ok_or_else(|| bad(cmd, "`kind` must be `all` or a cache kind id"))?;
    if id == "all" {
        return Ok(None);
    }
    Kind::from_id(id).map(Some).ok_or_else(|| bad(cmd, format!("unknown cache kind `{id}`; use `all` or one of {}", kind_ids())))
}

/// What `cache.purge` takes: the AI caches (`ai`, the default and Edit ▸
/// Purge ▸ AI Caches...), every kind (`all`, AI Engine ▸ Storage ▸ Purge All) or one kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scope {
    Ai,
    All,
    One(Kind),
}

impl Scope {
    fn takes(self, k: Kind) -> bool {
        match self {
            Scope::Ai => k.is_ai(),
            Scope::All => true,
            Scope::One(one) => k == one,
        }
    }
}

fn scope_p(p: &Value) -> Result<Scope> {
    const CMD: &str = "cache.purge";
    let given = p.get("kind").filter(|v| !v.is_null());
    match given.map(|v| v.as_str().ok_or_else(|| bad(CMD, "`kind` must be `ai`, `all` or a cache kind id"))).transpose()? {
        None | Some("ai") => Ok(Scope::Ai),
        Some(_) => Ok(kind_p(CMD, p)?.map_or(Scope::All, Scope::One)),
    }
}

/// The manager has its caches (a desktop session with a settings folder, or a Disk Cache folder).
fn running(_: &Session) -> std::result::Result<(), String> {
    if cache_budget::running() { Ok(()) } else { Err("disk caches are off".into()) }
}

fn status(s: &mut Session, _: &Value) -> Result<Value> {
    Ok(cache_budget::status(s).map(|c| c.to_json()).unwrap_or_else(|| json!({"available": false})))
}

/// `cache.purge {kind?, keepDepth?, dryRun?, wait?}`: the AI caches (`ai`, the default), one kind,
/// or (`all`) every kind including the render cache. Project assets are never touched
/// (`cache_budget::purge`). `dryRun` only says what would go (the UI's
/// confirmation shows it; agents can ask first).
fn purge(s: &mut Session, p: &Value) -> Result<Value> {
    let scope = scope_p(p)?;
    // `keepDepth` (set by the automation bridge while file access is
    // confined): the depth maps stay.
    let keep_depth = p.get("keepDepth").and_then(Value::as_bool).unwrap_or(false);
    if keep_depth && scope == Scope::One(Kind::Depth) {
        return Err(bad("cache.purge", "`keepDepth` keeps the depth maps: purge another kind"));
    }
    if !cache_budget::running() {
        return Err(bad("cache.purge", "disk caches are off"));
    }
    let takes = move |k: Kind| scope.takes(k) && !(keep_depth && k == Kind::Depth);
    let what = match scope {
        Scope::Ai => "AI caches",
        Scope::All => "all caches",
        Scope::One(k) => k.info().label,
    };
    if p.get("dryRun").and_then(Value::as_bool).unwrap_or(false) {
        return Ok(dry_run(s, &takes, what));
    }
    // Hollistic: deleting gigabytes of cache files froze the window for over a minute: the files
    // go on a background task (the Progress panel shows it) unless `wait: true`. (The engine's
    // tests budget a thread-local test cache: they purge in place.)
    let wait = p.get("wait").and_then(Value::as_bool).unwrap_or(false) || cfg!(test);
    let work = move || {
        let mut purged = match scope {
            Scope::One(k) => cache_budget::purge_kinds(Some(k), &[]),
            // Every kind but the render cache, less what this scope keeps.
            _ => {
                let keep: Vec<Kind> = Kind::ALL.into_iter().filter(|k| !takes(*k)).collect();
                cache_budget::purge_kinds(None, &keep)
            }
        };
        // And the flow library's RAM tier with the flow kind (its disk tier is purged
        // above; in tests, after the flow tests' turn, as Edit ▸ Purge).
        if takes(Kind::Flow) {
            let _turn = crate::test_support::depth_turn();
            effectcraft_effects::flow_retime::classic::clear_cache();
        }
        if scope == Scope::All {
            // `purge(None)` leaves the render cache to Edit ▸ Purge; here it is part of "all".
            purged.freed.extend(cache_budget::purge_kinds(Some(Kind::Render), &[]).freed);
            purged.freed.sort_by_key(|(k, _)| *k);
        }
        purged
    };
    let report = move |s: &mut Session, purged: cache_budget::Purged| {
        let total = purged.total();
        let by_kind: Map<String, Value> = purged.freed.iter().map(|(k, n)| (k.id().to_string(), json!(n))).collect();
        s.toast(format!("Purged {what}: {} (rebuilt when needed)", human(total)));
        let mut out = json!({"purged": by_kind, "total": total, "totalText": human(total)});
        if keep_depth {
            out["keptDepth"] = json!(true);
        }
        out
    };
    if wait {
        let purged = work();
        return Ok(report(s, purged));
    }
    s.spawn_task("cache.purge", "Purging caches", false, move |ctl| {
        ctl.quiet(); // the toast below says what was purged
        let purged = work();
        let apply: crate::jobs::Apply = Box::new(move |s: &mut Session| Ok(report(s, purged)));
        Ok(apply)
    })
}

/// What a purge would take, from the cache thread's latest sizes (nothing is deleted): `kinds`
/// lists each kind it takes (`id`, `label`, `bytes` and `text`: what can go now, the open project's audio
/// and running jobs' scratch excluded), `kept` the ids it leaves.
fn dry_run(s: &Session, takes: &dyn Fn(Kind) -> bool, what: &str) -> Value {
    let status = cache_budget::status(s);
    let bytes = |k: Kind| status.as_ref().and_then(|st| st.kinds.iter().find(|r| r.kind == k)).map_or(0, |r| r.bytes.saturating_sub(r.in_use));
    let (taken, kept): (Vec<Kind>, Vec<Kind>) = Kind::ALL.into_iter().partition(|k| takes(*k));
    let total = taken.iter().fold(0u64, |a, k| a.saturating_add(bytes(*k)));
    json!({
        "dryRun": true,
        "what": what,
        "kinds": taken.iter().map(|k| json!({"id": k.id(), "label": k.info().label, "bytes": bytes(*k), "text": human(bytes(*k))})).collect::<Vec<_>>(),
        "kept": kept.iter().map(|k| k.id()).collect::<Vec<_>>(),
        "total": total,
        "totalText": human(total),
    })
}

/// The floors a `floors: {kind: gb}` parameter names: `None` (JSON null) puts a kind back to its
/// default. Anything else than a finite number >= 0 is an error.
fn floors_p(p: &Value) -> Result<Vec<(Kind, Option<f64>)>> {
    const CMD: &str = "cache.setLimits";
    let Some(v) = p.get("floors").filter(|v| !v.is_null()) else { return Ok(vec![]) };
    let map = v.as_object().ok_or_else(|| bad(CMD, "`floors` must be {kind: gb}"))?;
    let mut out = vec![];
    for (id, gb) in map {
        let kind = Kind::from_id(id).ok_or_else(|| bad(CMD, format!("unknown cache kind `{id}`; use one of {}", kind_ids())))?;
        if gb.is_null() {
            out.push((kind, None));
            continue;
        }
        let gb =
            gb.as_f64().filter(|g| g.is_finite() && *g >= 0.0).ok_or_else(|| bad(CMD, format!("the floor of `{id}` must be a number of GB, 0 or more")))?;
        out.push((kind, Some(gb)));
    }
    Ok(out)
}

/// `cache.setLimits {totalGb?, floors?}`: the total is the Maximum Disk Cache Size setting, the
/// floors go to `cache.json`. Everything is checked before anything is written.
fn set_limits(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "cache.setLimits";
    let total = match p.get("totalGb").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let gb = v.as_f64().filter(|g| g.is_finite()).ok_or_else(|| bad(CMD, "`totalGb` must be a number"))?.round();
            if !TOTAL_GB.contains(&gb) {
                return Err(bad(CMD, "`totalGb` must be between 1 and 100000"));
            }
            Some(gb as u32)
        }
    };
    let floors = floors_p(p)?;
    // The new settings are built (and checked by `Prefs::set`) before the first write.
    let next = match total {
        Some(gb) => {
            let mut next = s.prefs.clone();
            next.set("disk.diskCacheMaxGb", json!(gb)).map_err(|e| bad(CMD, e))?;
            Some(next)
        }
        None => None,
    };
    if !floors.is_empty() {
        let store = s.config.clone().ok_or_else(|| bad(CMD, "there is no settings folder to keep cache.json in"))?;
        let (mut config, _) = CacheConfig::parse(store.read(CONFIG_FILE).as_deref());
        for (kind, gb) in &floors {
            config.set_floor(*kind, *gb);
        }
        store.write(CONFIG_FILE, &config.to_json()).map_err(|e| EngineError::Other(format!("saving {CONFIG_FILE}: {e}")))?;
    }
    if let Some(next) = next {
        // As `prefs.set` does; applying settings also hands the manager the new cache.json.
        s.prefs = next;
        s.prefs_changed();
        s.save_prefs();
    } else {
        cache_budget::on_disk_cache(s);
    }
    let (config, _) = CacheConfig::parse(s.config.as_ref().and_then(|c| c.read(CONFIG_FILE)).as_deref());
    let gib = GIB as f64;
    let floors_gb: Map<String, Value> = Kind::ALL.iter().map(|k| (k.id().to_string(), json!(config.floor(*k) as f64 / gib))).collect();
    Ok(json!({"totalGb": s.prefs.disk.disk_cache_max_gb, "floorsGb": floors_gb}))
}

/// `cache.openFolder {kind}`: the kind's folder (created if it is missing) in the file manager.
fn open_folder(s: &mut Session, p: &Value) -> Result<Value> {
    const CMD: &str = "cache.openFolder";
    let kind = kind_p(CMD, p)?.ok_or_else(|| bad(CMD, format!("give `kind`: one of {}", kind_ids())))?;
    let status = cache_budget::status(s).ok_or_else(|| bad(CMD, "disk caches are off"))?;
    let row = status.kinds.iter().find(|k| k.kind == kind).ok_or_else(|| bad(CMD, "unknown cache kind"))?;
    let folder = row.folder.clone().ok_or_else(|| bad(CMD, format!("{} has no folder yet", row.label)))?;
    std::fs::create_dir_all(&folder).map_err(|e| EngineError::Other(format!("creating {}: {e}", folder.display())))?;
    let path = folder.to_string_lossy().into_owned();
    s.events.push(crate::Event::OpenUrl(file_url(&path)));
    Ok(json!({"folder": path}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        query!("cache.status", "Cache Status", "{}", status),
        cmd!(
            "cache.purge",
            "Purge AI Caches",
            ["Edit", "Purge"],
            None,
            "{kind?: ai|all|<kind id> (default ai: the AI caches; all adds the render cache, conformed audio and waveform peaks), keepDepth?: bool, dryRun?: bool (only list what would go), wait?: bool}",
            running,
            purge
        ),
        cmd!("cache.setLimits", "Set Cache Limits", [], None, "{totalGb?, floors?: {kind: gb}}", always, set_limits),
        cmd!("cache.openFolder", "Open Cache Folder", [], None, "{kind}", running, open_folder),
    ]
}

#[cfg(test)]
#[path = "../tests_cache_cmds.rs"]
mod tests;

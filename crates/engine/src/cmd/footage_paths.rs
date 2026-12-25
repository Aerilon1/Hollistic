//! `footage.paths`, the files `file.collectFiles` would copy, so a confined agent
//! (`effectcraft-automation`'s `Confinement`) can be refused before a project's footage outside
//! its roots is copied into a write root.

use effectcraft_project::essential;
use effectcraft_project::{ItemId, ItemKind};
use serde_json::{Value, json};

use super::CommandSpec;
use crate::{Result, Session};

/// `footage.paths`: every file Collect Files reads (a footage item's file, or each file of its
/// image sequence), in project order, missing footage included (it is read too). Footage with no
/// path and no sequence has none (a sequence is listed by its files whatever `path` says).
/// So the list is a superset of Collect Files' own (it skips a sequence without
/// `path`; Export Template reads one), which only ever refuses more.
/// With `comp`, only the files `essential.exportTemplate` of that composition reads (the
/// footage its dependency walk reaches, data footage left out as there).
fn paths(s: &mut Session, p: &Value) -> Result<Value> {
    // A `comp` that names nothing is an error, never the whole list.
    let only: Option<Vec<ItemId>> = match p.get("comp") {
        None | Some(Value::Null) => None,
        Some(_) => Some(essential::dependencies(&s.project, super::comp_id(s, p)?)),
    };
    let mut list: Vec<&str> = vec![];
    for it in s.project.items.values() {
        let ItemKind::Footage(f) = &it.kind else { continue };
        if only.as_ref().is_some_and(|ids| !ids.contains(&it.id) || f.data.is_some()) || (f.path.is_empty() && f.sequence.is_empty()) {
            continue;
        }
        if f.sequence.is_empty() {
            list.push(&f.path);
        } else {
            list.extend(f.sequence.iter().map(String::as_str));
        }
    }
    Ok(json!({"paths": list}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![crate::query!(
        "footage.paths",
        "Footage Paths",
        "{comp?} → {paths: [..]} every file Collect Files would copy (with comp: the files its template export embeds)",
        paths
    )]
}

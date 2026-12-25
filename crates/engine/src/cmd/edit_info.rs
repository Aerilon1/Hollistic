//! What agents read about sequences, beside upstream's queries (`query.rs` calls in
//! one line each): `comp.info` says whether a comp is a sequence (and the master),
//! `project.summary` lists the sequences, and `sequence.info` adds the editing defaults, the view,
//! the work area and the gaps. The facts of single clips and tracks are
//! `effectcraft_project::edit_info` (below the engine).

use effectcraft_project::{Comp, ItemId, ItemKind};
use serde_json::{Map, Value, json};

use crate::Session;

/// `sequence` / `master` of a comp (merged into `comp.info`).
pub fn comp_flags(s: &Session, cid: ItemId, c: &Comp) -> Value {
    json!({"sequence": c.edit.is_some(), "master": s.project.settings.master == Some(cid)})
}

/// The sequences of the project for `project.summary`.
pub fn sequences(s: &Session) -> Vec<Value> {
    s.project
        .items
        .values()
        .filter_map(|i| match &i.kind {
            ItemKind::Comp(c) => c.edit.as_ref().map(|e| {
                json!({
                    "id": i.id.0, "name": i.name, "master": s.project.settings.master == Some(i.id), "duration": c.duration.seconds(),
                    "videoTracks": e.video_tracks.len(), "audioTracks": e.audio_tracks.len(),
                    "clips": c.layers.iter().filter(|l| l.clip.is_some()).count(),
                })
            }),
            _ => None,
        })
        .collect()
}

/// `sequence.info`'s extra top-level fields: the editing defaults (Settings ▸ Editing), which view
/// the sequence shows, its work area and its gaps.
pub fn sequence_extras(s: &Session, _cid: ItemId, comp: &Comp) -> Map<String, Value> {
    let mut o = Map::new();
    o.insert("defaults".into(), serde_json::to_value(&s.prefs.editing).unwrap_or_default());
    o.insert("view".into(), json!("edit")); // The only view; kept for scripts that read it
    o.insert("workArea".into(), json!([comp.work_area.0.seconds(), comp.work_area.1.seconds()]));
    o.insert("gaps".into(), json!(effectcraft_project::edit_info::gaps(comp)));
    o
}

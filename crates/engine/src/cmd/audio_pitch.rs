//! Preserve Pitch:
//! `layer.setPreservePitch {layers?, on}` (one undo step) and the layers it applies to. The
//! setting itself is `effectcraft_project::audio_pitch`; `layer.timeStretch {preservePitch?}`
//! sets it in its own edit.

use effectcraft_project::build::Ids;
use effectcraft_project::{ItemId, ItemKind, Layer, LayerId, LayerSource, Project, audio_pitch};
use serde_json::{Value, json};

use super::{CommandSpec, b_p, bad, has_layers, layers_p};
use crate::{EngineError, Result, Session, cmd};

pub const SET: &str = "layer.setPreservePitch";

/// Does `l` play sound (footage with audio, or a precomp)?
fn has_sound(project: &Project, l: &Layer) -> bool {
    match &l.source {
        LayerSource::Footage { item } => matches!(project.item(*item).map(|i| &i.kind), Some(ItemKind::Footage(f)) if f.has_audio),
        LayerSource::Comp { .. } => true,
        _ => false,
    }
}

/// The layers of `ids` in comp `cid` that have sound.
pub fn sound_layers(s: &Session, cid: ItemId, ids: &[LayerId]) -> Vec<LayerId> {
    let Some(c) = s.project.comp(cid) else { return vec![] };
    c.layers.iter().filter(|l| ids.contains(&l.id) && has_sound(&s.project, l)).map(|l| l.id).collect()
}

/// `layer.setPreservePitch {comp?, layers?, on}`.
fn set(s: &mut Session, p: &Value) -> Result<Value> {
    let on = b_p(p, "on").ok_or_else(|| bad(SET, "`on`: true or false"))?;
    let (cid, ids) = layers_p(s, p)?;
    let sound = sound_layers(s, cid, &ids);
    if sound.is_empty() {
        return Err(bad(SET, "Preserve Pitch needs a layer with sound (footage with audio or a precomp)"));
    }
    s.edit("Preserve Pitch", None, |proj, _| {
        let mut next = proj.next_id;
        let comp = proj.comp_mut(cid).ok_or(EngineError::NoComp)?;
        for l in comp.layers.iter_mut().filter(|l| sound.contains(&l.id)) {
            audio_pitch::set_preserve_pitch(l, on, || Ids(&mut next).alloc());
        }
        proj.next_id = proj.next_id.max(next);
        Ok(())
    })?;
    Ok(json!({"layers": sound.iter().map(|l| l.0).collect::<Vec<_>>(), "on": on}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![cmd!(
        "layer.setPreservePitch",
        "Preserve Pitch",
        [],
        None,
        "{comp?, layers?, on: bool} → {layers, on}. A stretched layer keeps its sound's pitch (on) or changes it with the speed (off, the default); Time Remap and reversed layers ignore it. Layers without sound are skipped; none with sound is an error. One undo step",
        has_layers,
        set
    )]
}

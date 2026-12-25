//! `audio.eqPreset`: which EQ of a layer a preset goes on, and the write.

use effectcraft_effects::audio_eq::{self, Preset};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Comp, ItemId, LayerId, Project};

use crate::{Fault, Result};

/// The preset ids, comma separated (for the refusal that lists them).
pub fn known_presets() -> String {
    audio_eq::PRESETS.iter().map(|pr| pr.id).collect::<Vec<_>>().join(", ")
}

/// The uid of layer `lid`'s EQ: the one with uid `effect` when given, else its first EQ.
pub fn find_eq(comp: &Comp, lid: LayerId, effect: Option<u64>) -> Option<u64> {
    comp.layer(lid)
        .and_then(|l| l.props.group("effects"))
        .and_then(|g| g.groups().find(|g| g.match_id == audio_eq::ID && effect.is_none_or(|u| g.uid == u)).map(|g| g.uid))
}

/// Set every band slot, Output Gain and Auto Gain of the EQs `targets` (layer, uid) to preset `pr`;
/// their keyframes are removed.
pub fn set_preset(proj: &mut Project, cid: ItemId, targets: &[(LayerId, u64)], pr: &Preset) -> Result<()> {
    let values: Vec<(&'static str, KV)> = audio_eq::preset_values(pr);
    let cm = proj.comp_mut(cid).ok_or(Fault::NoComp)?;
    for (lid, uid) in targets {
        let l = cm.layer_mut(*lid).ok_or(Fault::NoComp)?;
        let g = l.props.find_group_mut(*uid).ok_or_else(|| Fault::bad("the EQ is gone"))?;
        for (pid, v) in &values {
            if let Some(prop) = g.prop_mut(pid) {
                prop.keys.clear();
                prop.value = v.clone();
            }
        }
    }
    Ok(())
}

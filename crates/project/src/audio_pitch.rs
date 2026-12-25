//! Preserve Pitch: a layer whose
//! Audio group holds the checkbox `audio/preservePitch` (on) plays a constant Time Stretch at the
//! source's pitch (WSOLA in the mixdown) instead of the tape-speed pitch change (off
//! by default). The property exists only while it is on, so old projects and the interchange
//! exporter see nothing new (the `audio_tracks.rs` pattern). Time Remap layers and reversed clips
//! ignore it.

use effectcraft_keyframe::Value;

use crate::Layer;
use crate::props::{Node, ParamUi, Property};

/// The checkbox's path below the layer's property root.
pub const PATH: &str = "audio/preservePitch";
const MATCH: &str = "preservePitch";
const NAME: &str = "Preserve Pitch";

/// Does `l` keep its pitch when stretched?
pub fn preserve_pitch(l: &Layer) -> bool {
    matches!(l.props.prop(PATH).map(|p| &p.value), Some(Value::Bool(true)))
}

/// Turn Preserve Pitch on or off for `l` (`uid`: the new property's uid, asked only when one is
/// added). Off removes the property. `false` when `l` has no Audio group (nothing changed).
pub fn set_preserve_pitch(l: &mut Layer, on: bool, uid: impl FnOnce() -> u64) -> bool {
    let Some(audio) = l.props.group_mut("audio") else { return false };
    if on {
        match audio.get_mut(MATCH) {
            Some(p) => p.value = Value::Bool(true),
            None => {
                let mut prop = Property::new(uid(), MATCH, NAME, Value::Bool(true)).with_ui(ParamUi::Checkbox);
                prop.static_only = true;
                audio.children.push(prop.into());
            }
        }
    } else {
        audio.children.retain(|n| !matches!(n, Node::Prop(q) if q.match_id == MATCH));
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Comp, ItemKind, Label, LayerSource, Project, build};

    #[test]
    fn turning_it_off_restores_the_layer() {
        let mut p = Project::default();
        let comp = Comp::new(64, 64, effectcraft_time::FrameRate::new(25, 1), effectcraft_time::Tick::from_seconds_f64(2.0));
        let item = p.add_item("a.wav", Label::SeaFoam, None, ItemKind::Footage(crate::Footage { has_audio: true, ..Default::default() }));
        let mut l = build::layer(&mut p, &comp, "Voice", LayerSource::Footage { item }, (64, 64), None);
        let before = serde_json::to_string(&l).unwrap();
        assert!(!preserve_pitch(&l));
        assert!(set_preserve_pitch(&mut l, true, || 9_999));
        assert!(preserve_pitch(&l));
        assert!(l.props.prop(PATH).is_some_and(|p| p.static_only));
        // On twice keeps one property.
        assert!(set_preserve_pitch(&mut l, true, || 10_000));
        assert_eq!(l.props.group("audio").unwrap().children.iter().filter(|n| matches!(n, Node::Prop(q) if q.match_id == MATCH)).count(), 1);
        assert!(set_preserve_pitch(&mut l, false, || 0));
        assert!(!preserve_pitch(&l));
        assert_eq!(serde_json::to_string(&l).unwrap(), before, "off: the layer's JSON is the original");
    }
}

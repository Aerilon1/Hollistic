//! Audio visualisers that follow their comp's sound instead of one layer: Audio
//! Spectrum, Audio Waveform and Smooth Spectrum's Audio Source ▸ Sequence Mix (what the comp
//! plays) or All Audio Layers (every layer's own sound, summed). The parameter's id and what
//! such a visualiser hears, for the frame caches ([`crate::Project::heard_layers`]).

use crate::{ItemId, Layer, LayerId, Project};
use effectcraft_keyframe::Value;

/// The visualisers' Audio Source parameter (a popup; its options are append-only).
pub const PARAM: &str = "audioFrom";

/// Audio Source's choices (popup indices): the Audio Layer parameter, as in earlier versions.
pub const FROM_LAYER: u32 = 0;
/// The comp's mix as it plays (Audio Levels, mutes, solos, audio effects, buses, precomps).
pub const FROM_MIX: u32 = 1;
/// Every footage layer's own sound (as Audio Layer reads one) inside its in / out span, summed:
/// no levels or effects (a layer with its Audio switch off isn't heard).
pub const FROM_ALL_LAYERS: u32 = 2;

/// Audio Source's option labels, in index order.
pub const OPTIONS: [&str; 3] = ["Audio Layer", "Sequence Mix", "All Audio Layers"];

/// Whether an effect of `l` may hear its comp's sound: Audio Source away from Audio Layer, now or
/// at a key, or driven by an expression (disabled effects count too: turning one on is an edit).
pub fn hears_comp(l: &Layer) -> bool {
    l.effects().is_some_and(|fx| {
        fx.groups()
            .any(|g| g.prop(PARAM).is_some_and(|p| p.has_expression() || std::iter::once(&p.value).chain(p.keys.iter().map(|k| &k.value)).any(not_layer)))
    })
}

fn not_layer(v: &Value) -> bool {
    matches!(v, Value::Enum(e) if *e != FROM_LAYER)
}

/// Every (comp, layer) a visualiser hears through its comp's sound: all the layers of a comp
/// holding one (`Project::heard_layers` then walks into their precomps).
pub fn heard(project: &Project) -> Vec<(ItemId, LayerId)> {
    project.comps().filter(|(_, c)| c.layers.iter().any(hears_comp)).flat_map(|(id, c)| c.layers.iter().map(move |l| (*id, l.id))).collect()
}

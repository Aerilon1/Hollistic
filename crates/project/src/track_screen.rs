//! The screen replacement helper's data: a tracker's "automatic" Motion Target (the
//! layer above the tracked layer, resolved when it is needed, so a replacement added after
//! `track.new` is the target) and the low-confidence frames the Tracker panel's quality strip shows.
//!
//! The automatic flag is a list of tracker uids on the tracked [`Layer`] (`Layer::auto_target`),
//! not a field of [`TrackerSettings`]: upstream's settings keep their saved shape.

use effectcraft_time::Tick;

use crate::tracking::TrackKind;
use crate::{Comp, Layer, LayerId, PropGroup, Uid};

/// The layer directly above `lid` in `comp` (the default Motion Target).
pub fn layer_above(comp: &Comp, lid: LayerId) -> Option<LayerId> {
    let i = comp.layers.iter().position(|l| l.id == lid)?;
    i.checked_sub(1).map(|i| comp.layers[i].id)
}

impl Layer {
    /// Whether the tracker's Motion Target follows the layer above.
    pub fn auto_target_of(&self, tracker: Uid) -> bool {
        self.auto_target.contains(&tracker)
    }

    /// Turns "the target is the layer above" on or off for a tracker.
    pub fn set_auto_target(&mut self, tracker: Uid, on: bool) {
        self.auto_target.retain(|u| *u != tracker);
        if on {
            self.auto_target.push(tracker);
        }
    }
}

/// The Motion Target the tracker applies to: the layer above while the target is automatic (and
/// the track type has a target to follow), else the target `Edit Target…` stored.
pub fn effective_target(comp: &Comp, layer: &Layer, tracker: Uid) -> Option<LayerId> {
    let (_, st) = layer.tracker(tracker)?;
    if layer.auto_target_of(tracker) && !matches!(st.kind, TrackKind::Stabilize | TrackKind::Raw) {
        return layer_above(comp, layer.id);
    }
    st.target
}

/// What a confidence key says about one analysed frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QualityKey {
    /// Layer time of the key.
    pub time: Tick,
    /// The lowest confidence of any track point at this key, percent.
    pub worst: f64,
}

/// The analysed frames of a tracker with the worst confidence of its points on each, by layer time.
pub fn quality_keys(tracker: &PropGroup) -> Vec<QualityKey> {
    let mut worst: std::collections::BTreeMap<Tick, f64> = std::collections::BTreeMap::new();
    for p in tracker.track_points().filter_map(|g| g.get("confidence")) {
        for k in &p.keys {
            let c = k.value.as_f64();
            worst.entry(k.time).and_modify(|w| *w = w.min(c)).or_insert(c);
        }
    }
    worst.into_iter().map(|(time, worst)| QualityKey { time, worst }).collect()
}

/// Layer times of the analysed frames where any point's confidence is below `threshold` percent.
pub fn lost_times(tracker: &PropGroup, threshold: f64) -> Vec<Tick> {
    quality_keys(tracker).into_iter().filter(|k| k.worst < threshold).map(|k| k.time).collect()
}

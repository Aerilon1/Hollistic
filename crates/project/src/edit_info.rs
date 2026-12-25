//! What agents read about a sequence's clips, as plain JSON of project types (the
//! engine's `commands/edit_info.rs` adds the parts that need the session: comp flags, the editing
//! defaults, the view). Lives here, below the engine, so the engine's compile funnel stays thin.

use effectcraft_time::Tick;
use serde_json::{Map, Value, json};

use crate::edit_sequence::{self, Track};
use crate::{Comp, Layer, LayerSource};

fn secs(t: Tick) -> f64 {
    t.seconds()
}

/// A sequence layer's clip facts (None for a layer of a plain comp): the lanes of its picture and
/// sound bars, its kind, its link group, its fades and its transition.
pub fn layer_clip(l: &Layer) -> Option<Value> {
    let m = l.clip.as_ref()?;
    let kind = if l.caption.is_some() {
        "caption"
    } else if edit_sequence::is_adjustment_clip(l) {
        "adjustment" // Adjustment clips
    } else if edit_sequence::is_fx(l) {
        "fx"
    } else {
        match (m.video.is_some(), m.audio.is_some()) {
            (true, true) => "av",
            (false, true) => "audio",
            _ => "video",
        }
    };
    Some(json!({
        "link": m.link, "lane": {"video": m.video, "audio": m.audio}, "kind": kind,
        "fadeIn": m.fade_in.map(|f| secs(f.len)), "fadeOut": m.fade_out.map(|f| secs(f.len)),
        "transition": m.transition_in.map(|t| t.kind.id()),
    }))
}

/// Add the `clip` object to a layer's JSON (one line in `query.rs::layer_json`).
pub fn add_clip(o: &mut Value, l: &Layer) {
    if let Some(c) = layer_clip(l) {
        o["clip"] = c;
    }
}

/// `sequence.info`'s extra per-clip fields: the transition (kind, length, partner clip), the
/// source (item, in, out in source seconds) and the switches.
pub fn clip_extras(comp: &Comp, l: &Layer) -> Map<String, Value> {
    let mut o = Map::new();
    let idx = comp.layers.iter().position(|x| x.id == l.id);
    if let (Some(m), Some(i)) = (l.clip.as_ref(), idx)
        && let Some(t) = m.transition_in
    {
        let partner = edit_sequence::partner(comp, i, false).or_else(|| edit_sequence::partner(comp, i, true)).and_then(|p| comp.layers.get(p));
        let length = partner.map(|a| secs(a.out_point.min(l.out_point) - l.in_point));
        o.insert("transitionInfo".into(), json!({"kind": t.kind.id(), "length": length, "partner": partner.map(|a| a.id.0)}));
    }
    let item = match &l.source {
        LayerSource::Footage { item } | LayerSource::Comp { item } | LayerSource::Solid { item } => Some(item.0),
        _ => None,
    };
    o.insert("source".into(), json!({"item": item, "in": secs(l.layer_time(l.in_point)), "out": secs(l.layer_time(l.out_point))}));
    o.insert("switches".into(), serde_json::to_value(&l.switches).unwrap_or_default());
    o
}

/// `sequence.info`'s extra per-track fields.
pub fn track_extras(t: &Track) -> Value {
    json!({"gain": t.gain_db, "height": serde_json::to_value(t.height).unwrap_or_default()})
}

/// The gaps of a sequence: on each track, the stretch before the first clip and between clips
/// (`from`, `to` in seconds), the ones Close Gap closes. Captions have none.
pub fn gaps(comp: &Comp) -> Vec<Value> {
    let mut out = vec![];
    for audio in [false, true] {
        let lanes = comp.edit.as_ref().map_or(0, |e| e.tracks(audio).len());
        for lane in 0..lanes {
            let mut on: Vec<(Tick, Tick)> = comp
                .layers
                .iter()
                .filter(|l| l.caption.is_none() && l.clip.as_ref().and_then(|m| m.lane(audio)) == Some(lane as u16))
                .map(|l| (l.in_point, l.out_point))
                .collect();
            on.sort();
            let mut end = Tick::ZERO;
            for (a, b) in on {
                if a > end {
                    out.push(json!({"lane": lane, "audio": audio, "from": secs(end), "to": secs(a)}));
                }
                end = end.max(b);
            }
        }
    }
    out
}

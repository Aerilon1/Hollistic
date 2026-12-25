//! Flicker on the beat in a project: the
//! renderer hands the effect the clip's in point and the comp markers inside the clip, and the
//! session's layer cache re-renders a cached solid when a trim or a marker moves the hits.

use std::sync::Arc;

use effectcraft_effects::{flicker as fl, on_beat};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{ItemId, LayerId, Marker};
use effectcraft_time::Tick;
use serde_json::json;

use effectcraft_engine::Session;

/// A 32×18 comp with a grey solid whose layer starts at comp 10.3 s and is cut in at 12.0 s,
/// with a 2 Hz strobe (+3 stops, every flash kept): (session, comp, layer, effect).
fn scene() -> (Session, ItemId, u64, u64) {
    let mut s = Session::default();
    let cid = s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 30, "duration": 20})).unwrap()["comp"].as_u64().unwrap();
    let layer = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#404040"})).unwrap()["layer"].as_u64().unwrap();
    let fx = s.execute("effect.apply", json!({"effect": fl::ID, "layers": [layer]})).unwrap()["effects"][0].as_u64().unwrap();
    for (path, v) in [
        ("mode", KV::Enum(4)),
        ("rate", KV::Scalar(2.0)),
        ("smoothness", KV::Scalar(0.0)),
        ("randomness", KV::Scalar(0.0)),
        ("targets/brightness", KV::Scalar(3.0)),
    ] {
        set(&mut s, ItemId(cid), layer, fx, path, v);
    }
    let l = Arc::make_mut(&mut s.project).comp_mut(ItemId(cid)).unwrap().layer_mut(LayerId(layer)).unwrap();
    l.start_time = Tick::from_seconds_f64(10.3);
    l.in_point = Tick::from_seconds_f64(12.0);
    l.out_point = Tick::from_seconds_f64(16.0);
    (s, ItemId(cid), layer, fx)
}

fn set(s: &mut Session, cid: ItemId, layer: u64, fx: u64, path: &str, v: KV) {
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
    let prop = l.props.find_group(fx).unwrap().prop(path).unwrap().uid;
    s.execute("prop.set", json!({"layer": layer, "prop": prop, "value": v.to_json()})).unwrap();
}

/// Whether the plate flashes at comp time `t` (its centre is well above its grey).
fn lit(s: &Session, cid: ItemId, t: f64) -> bool {
    let img = s.render(cid, Tick::from_seconds_f64(t), Default::default());
    let px = img.get(16, 9);
    px[0] > 0.4
}

#[test]
fn a_strobe_counts_from_the_clips_in_point_and_follows_a_trim() {
    let (mut s, cid, layer, fx) = scene();
    assert!(lit(&s, cid, 12.05) && lit(&s, cid, 12.55) && lit(&s, cid, 13.05), "flashes on 12.0, 12.5, 13.0");
    assert!(!lit(&s, cid, 12.3) && !lit(&s, cid, 12.8), "dark between them");
    // Layer Start (a saved instance): counted from comp 10.3 s, the flash is at 12.3.
    set(&mut s, cid, layer, fx, fl::PHASE_FROM, KV::Enum(on_beat::PHASE_LAYER_START));
    assert!(lit(&s, cid, 12.35) && !lit(&s, cid, 12.05), "Layer Start is off the beat");
    set(&mut s, cid, layer, fx, fl::PHASE_FROM, KV::Enum(on_beat::PHASE_IN_POINT));
    // A trim moves the beat: 12.3 was dark (cached), cut in at 12.1 it flashes.
    assert!(!lit(&s, cid, 12.3));
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(LayerId(layer)).unwrap().in_point = Tick::from_seconds_f64(12.1);
    assert!(lit(&s, cid, 12.3), "the cached layer re-renders after the trim");
}

#[test]
fn sequence_markers_hit_on_the_comps_markers_and_follow_a_moved_marker() {
    let (mut s, cid, layer, fx) = scene();
    set(&mut s, cid, layer, fx, "trigger", KV::Enum(on_beat::FLICKER_TRIGGER_MARKERS));
    let marker = |t: f64| Marker { time: Tick::from_seconds_f64(t), ..Default::default() };
    // One inside the clip, one just before its in point (outside its span: its flash would still
    // show at 12.02).
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().markers = vec![marker(11.95), marker(13.0)];
    assert!(lit(&s, cid, 13.02), "a hit on the marker");
    assert!(!lit(&s, cid, 13.5) && !lit(&s, cid, 12.05) && !lit(&s, cid, 12.5), "none elsewhere (no Rate cells)");
    assert!(!lit(&s, cid, 12.02), "nothing from the marker before the in point");
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().markers = vec![marker(13.4)];
    assert!(lit(&s, cid, 13.5), "the cached layer re-renders after the marker moved");
    assert!(!lit(&s, cid, 13.02));
}

/// The disk cache counts the comp's markers as pixels only while an
/// instance fires on them: under Trigger ▸ Rate a new marker keeps the key, under Sequence
/// Markers a moved marker changes it.
#[test]
fn the_disk_key_counts_markers_only_under_sequence_markers() {
    let (mut s, cid, layer, fx) = scene();
    let key = |s: &Session| effectcraft_render::disk_cache::comp_content_key(&s.project, cid);
    let marker = |t: f64| Marker { time: Tick::from_seconds_f64(t), ..Default::default() };
    let rate = key(&s);
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().markers = vec![marker(13.0)];
    assert_eq!(key(&s), rate, "Trigger ▸ Rate: a marker changes no pixels");
    set(&mut s, cid, layer, fx, "trigger", KV::Enum(on_beat::FLICKER_TRIGGER_MARKERS));
    let at_13 = key(&s);
    Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().markers = vec![marker(13.4)];
    assert_ne!(key(&s), at_13, "Sequence Markers: a moved marker is new pixels");
}

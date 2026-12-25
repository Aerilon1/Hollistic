//! Pin Field 3D in a project: applied to an audio layer with no Audio Layer it
//! lifts its spectrum by that layer's own sound, and a viewer orbit drag (its `prop.set` steps
//! under one merge key) is one undo step.

use std::sync::Arc;

use effectcraft_effects::pinfield as pf;
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// A 600 Hz tone, both channels.
struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let t0 = start.seconds();
        Some((0..frames).flat_map(|i| [(0.6 * (std::f64::consts::TAU * 600.0 * (t0 + i as f64 / f64::from(rate))).sin()) as f32; 2]).collect())
    }
}

/// A 160×90 comp holding one audio layer: (session, comp, layer).
fn scene() -> (Session, ItemId, u64) {
    let mut s = Session { footage: Arc::new(Tone), ..Default::default() };
    let cid = s.execute("comp.new", json!({"name": "Main", "width": 160, "height": 90, "duration": 4})).unwrap()["comp"].as_u64().unwrap();
    let f = Footage {
        path: "engine-pinfield-tone.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(4.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Tone", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let layer = s.execute("layer.addItem", json!({"item": item.0})).unwrap()["layer"].as_u64().unwrap();
    (s, ItemId(cid), layer)
}

/// The uid of parameter `path` (`camera/orbit`) of effect `fx` on `layer`.
fn uid_of(s: &Session, cid: ItemId, layer: u64, fx: u64, path: &str) -> u64 {
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
    let g = l.props.find_group(fx).unwrap();
    match path.split_once('/') {
        Some((sub, leaf)) => g.sub(sub).unwrap().prop(leaf).unwrap().uid,
        None => g.prop(path).unwrap().uid,
    }
}

fn value(s: &Session, cid: ItemId, layer: u64, fx: u64, path: &str) -> KV {
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
    let g = l.props.find_group(fx).unwrap();
    match path.split_once('/') {
        Some((sub, leaf)) => g.sub(sub).unwrap().prop(leaf).unwrap().value.clone(),
        None => g.prop(path).unwrap().value.clone(),
    }
}

fn set(s: &mut Session, cid: ItemId, layer: u64, fx: u64, path: &str, v: KV, merge: Option<&str>) {
    let prop = uid_of(s, cid, layer, fx, path);
    let mut p = json!({"layer": layer, "prop": prop, "value": v.to_json()});
    if let Some(m) = merge {
        p["merge"] = json!(m);
    }
    s.execute("prop.set", p).unwrap();
}

fn frame(s: &Session, cid: ItemId) -> Image {
    s.render(cid, Tick::from_seconds_f64(1.0), Default::default())
}

#[test]
fn on_an_audio_layer_pin_field_lifts_by_its_own_sound() {
    let (mut s, cid, layer) = scene();
    let r = s.execute("effect.apply", json!({"effect": pf::ID, "layers": [layer]})).unwrap();
    let fx = r["effects"][0].as_u64().unwrap();
    assert_eq!(value(&s, cid, layer, fx, "audioLayer"), KV::Layer(None), "no stored id: the renderer reads the layer itself");
    set(&mut s, cid, layer, fx, "colour", KV::Enum(pf::COLOUR_SOLID), None);
    set(&mut s, cid, layer, fx, "height", KV::Scalar(40.0), None);
    let flat = frame(&s, cid);
    assert!(flat.data.iter().any(|p| p[3] > 0.5), "the field draws on the audio layer's canvas");
    set(&mut s, cid, layer, fx, "mapTo", KV::Enum(pf::MAP_SPECTRUM), None);
    let lifted = frame(&s, cid);
    let moved = flat.data.iter().zip(&lifted.data).filter(|(a, b)| (a[3] - b[3]).abs() > 0.25).count();
    assert!(moved > 20, "the 600 Hz band lifts its columns ({moved} px moved)");
}

/// Hollistic: on a clip without sound a new Pin Field 3D listens to the music, so "Spectrum across
/// X" isn't a flat sheet until a layer is picked.
#[test]
fn a_new_pin_field_on_a_silent_clip_reads_the_music() {
    let (mut s, cid, music) = scene();
    let solid = s.execute("layer.newSolid", json!({"color": [0, 0, 0]})).unwrap()["layer"].as_u64().unwrap();
    for (layer, want) in [(solid, Some(music)), (music, None)] {
        let fx = s.execute("effect.apply", json!({"effect": pf::ID, "layers": [layer]})).unwrap()["effects"][0].as_u64().unwrap();
        assert_eq!(value(&s, cid, layer, fx, "audioLayer"), KV::Layer(want));
    }
}

#[test]
fn an_orbit_drag_is_one_undo_step() {
    let (mut s, cid, layer) = scene();
    let r = s.execute("effect.apply", json!({"effect": pf::ID, "layers": [layer]})).unwrap();
    let fx = r["effects"][0].as_u64().unwrap();
    let (orbit, tilt) = (value(&s, cid, layer, fx, pf::ORBIT), value(&s, cid, layer, fx, pf::TILT));
    // What fx_handles sends for three steps of one drag: Orbit and Tilt, one merge key.
    let key = format!("pinfield.{fx}.orbit.1");
    for k in 1..=3 {
        set(&mut s, cid, layer, fx, pf::ORBIT, KV::Scalar(10.0 * f64::from(k)), Some(&key));
        set(&mut s, cid, layer, fx, pf::TILT, KV::Scalar(35.0 + 5.0 * f64::from(k)), Some(&key));
    }
    assert_eq!(value(&s, cid, layer, fx, pf::ORBIT), KV::Scalar(30.0));
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(value(&s, cid, layer, fx, pf::ORBIT), orbit, "one undo restores the orbit");
    assert_eq!(value(&s, cid, layer, fx, pf::TILT), tilt, "and the tilt");
    let l = s.project.comp(cid).unwrap().layer(LayerId(layer)).unwrap();
    assert!(l.props.find_group(fx).is_some(), "the effect itself stays");
}

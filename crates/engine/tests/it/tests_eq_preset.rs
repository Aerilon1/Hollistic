//! `audio.eqPreset` (moved here from the engine lib's `commands/audio.rs`).

use effectcraft_effects::audio_eq::{self, BAND_IDS, ENABLE, FREQUENCY, GAIN, SLOPE, TYPE};
use effectcraft_keyframe::Value as KV;
use effectcraft_project::{LayerId, PropGroup};
use serde_json::json;

use effectcraft_engine::Session;

fn setup() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 160, "height": 90, "frameRate": 25, "duration": 2})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "S", "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.state.selected_layers = vec![LayerId(lid)];
    (s, lid)
}

fn eqs(s: &Session, lid: u64) -> Vec<PropGroup> {
    let l = s.active_comp().unwrap().layer(LayerId(lid)).unwrap();
    l.effects().map(|fx| fx.groups().filter(|g| g.match_id == audio_eq::ID).cloned().collect()).unwrap_or_default()
}

fn val(g: &PropGroup, id: &str) -> KV {
    g.get(id).unwrap().value.clone()
}

#[test]
fn eq_preset_adds_an_eq_in_one_undo_step() {
    let (mut s, lid) = setup();
    let undo = s.history.undo.len();
    let r = s.execute("audio.eqPreset", json!({"preset": "voiceLowRolloff"})).unwrap();
    assert_eq!(r["added"], json!([true]));
    assert_eq!(s.history.undo.len(), undo + 1, "adding the EQ and setting it is one undo step");
    let list = eqs(&s, lid);
    assert_eq!(list.len(), 1);
    let g = &list[0];
    assert_eq!(val(g, BAND_IDS[0][ENABLE]), KV::Bool(true));
    assert_eq!(val(g, BAND_IDS[0][TYPE]), KV::Enum(audio_eq::BandType::LowCut.index()));
    assert_eq!(val(g, BAND_IDS[0][FREQUENCY]), KV::Scalar(100.0));
    assert_eq!(val(g, BAND_IDS[0][SLOPE]), KV::Enum(audio_eq::slope_index(24)));
    assert_eq!(val(g, BAND_IDS[1][TYPE]), KV::Enum(audio_eq::BandType::Bell.index()));
    for ids in &BAND_IDS[2..] {
        assert_eq!(val(g, ids[ENABLE]), KV::Bool(false), "{}", ids[ENABLE]);
    }
    s.execute("edit.undo", json!({})).unwrap();
    assert!(eqs(&s, lid).is_empty(), "one undo removes the EQ again");
}

#[test]
fn eq_preset_sets_the_existing_eq_and_clears_its_keys() {
    let (mut s, lid) = setup();
    let uid = s.execute("effect.apply", json!({"layer": lid, "effect": audio_eq::ID})).unwrap()["effects"][0].as_u64().unwrap();
    // Animate band 1's gain (two keys): the preset sets it, so its keys go.
    for (t, v) in [(0.0, 4.0), (1.0, -4.0)] {
        s.execute("prop.addKey", json!({"layer": lid, "path": format!("effects/#1/{}", BAND_IDS[0][GAIN]), "time": t, "value": v})).unwrap();
    }
    assert_eq!(eqs(&s, lid)[0].get(BAND_IDS[0][GAIN]).unwrap().keys.len(), 2);
    let undo = s.history.undo.len();
    let r = s.execute("audio.eqPreset", json!({"layers": [lid], "effect": uid, "preset": "voiceDeMud"})).unwrap();
    assert_eq!((r["added"].clone(), r["effects"].clone()), (json!([false]), json!([uid])));
    assert_eq!(s.history.undo.len(), undo + 1);
    let list = eqs(&s, lid);
    assert_eq!(list.len(), 1, "no second EQ");
    let g = &list[0];
    assert_eq!(val(g, BAND_IDS[0][GAIN]), KV::Scalar(-3.0));
    assert_eq!(val(g, BAND_IDS[0][FREQUENCY]), KV::Scalar(300.0));
    assert!(g.get(BAND_IDS[0][GAIN]).unwrap().keys.is_empty(), "the preset removes the keys");
    assert_eq!(val(g, BAND_IDS[1][ENABLE]), KV::Bool(false));
    // Bad requests.
    assert!(s.execute("audio.eqPreset", json!({"preset": "nope"})).is_err());
    assert!(s.execute("audio.eqPreset", json!({})).is_err());
    assert!(s.execute("audio.eqPreset", json!({"preset": "bassBoost", "effect": 999_999})).is_err());
}

#[test]
fn every_preset_applies() {
    for pr in audio_eq::PRESETS {
        let (mut s, lid) = setup();
        s.execute("audio.eqPreset", json!({"layers": [lid], "preset": pr.id})).unwrap();
        assert_eq!(eqs(&s, lid).len(), 1, "{}", pr.id);
    }
}

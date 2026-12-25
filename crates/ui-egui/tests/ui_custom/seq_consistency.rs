//! The Edit timeline's clip bars show a layer's parent, track matte and 3D state.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::vec2;
use egui_kittest::Harness;
use serde_json::json;

/// Master sequence (30 s) with precomp "A" (4 s) twice: clip `a` on V1 at 0 s and `b` on V2 at
/// 6 s. `setup` runs on the session before the app opens.
fn harness(setup: impl FnOnce(&mut Session, u64, u64)) -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let item = s.execute("comp.new", json!({"name": "A", "width": 160, "height": 90, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    let a = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let b = s.execute("clip.add", json!({"item": item, "lane": 1, "time": 6})).unwrap()["layer"].as_u64().unwrap();
    setup(&mut s, a, b);
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, a, b)
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

#[test]
fn a_parented_3d_clip_with_a_matte_shows_its_badges() {
    let (h, a, b) = harness(|s, a, b| {
        s.execute("layer.setParent", json!({"layers": [a], "parent": b, "compensate": false})).unwrap();
        s.execute("layer.setSwitch", json!({"layers": [a], "switch": "threeD", "value": true})).unwrap();
        s.execute("layer.setTrackMatte", json!({"layer": a, "matte": b, "kind": "luma"})).unwrap();
    });
    for key in ["parent", "matte", "threeD"] {
        assert!(has(&h, &format!("edit.clip.{a}.badge.{key}")), "{key}");
    }
    let matte = h.state().auto.find(&format!("edit.clip.{a}.badge.matte")).unwrap().label.clone();
    assert!(matte.contains("Luma"), "the matte type is in the tooltip: {matte}");
    // The plain clip has none.
    for key in ["parent", "matte", "threeD"] {
        assert!(!has(&h, &format!("edit.clip.{b}.badge.{key}")), "{key}");
    }
}

#[test]
fn a_plain_clip_has_no_badges() {
    let (h, a, _) = harness(|_, _, _| {});
    assert!(has(&h, &format!("edit.clip.{a}.video")));
    assert!(!has(&h, &format!("edit.clip.{a}.badge.parent")));
}

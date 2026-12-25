//! The Timeline's time ruler with real input: Alt+wheel zooms out until the whole comp shows;
//! The Time Navigator's ends drag to zoom and `;` toggles frame level / the whole comp;
//! Markers dragged out of the composition marker bin.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// A 10-minute comp with one solid, zoomed in on its start.
fn harness() -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Long", "width": 320, "height": 180, "frameRate": 30, "duration": 600})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    let layer = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    let mut app = EffectcraftApp::new(s);
    app.ui.timeline.pps = Some(200.0);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(3);
    (h, layer)
}

/// As in After Effects, Numpad * marks the selected layers at the current time; only with
/// no layer selected does it add a composition marker.
#[test]
fn numpad_star_marks_the_selected_layer() {
    let (mut h, layer) = harness();
    let comp_markers =
        |h: &Harness<'_, EffectcraftApp>| -> Vec<f64> { h.state().session.active_comp().unwrap().markers.iter().map(|m| m.time.seconds()).collect() };
    let layer_markers = |h: &Harness<'_, EffectcraftApp>| -> Vec<f64> {
        let comp = h.state().session.active_comp().unwrap();
        comp.layer(effectcraft_engine::project::LayerId(layer)).unwrap().markers.iter().map(|m| m.time.seconds()).collect()
    };
    let star = |h: &mut Harness<'_, EffectcraftApp>, time: f64| {
        h.state_mut().session.execute("time.set", json!({"time": time})).unwrap();
        h.event(Event::Text("*".into()));
        h.run_steps(2);
    };
    h.state_mut().session.execute("layer.select", json!({"layers": [layer]})).unwrap();
    star(&mut h, 2.0);
    assert_eq!((layer_markers(&h), comp_markers(&h)), (vec![2.0], vec![]));
    h.state_mut().session.execute("edit.deselectAll", json!({})).unwrap();
    star(&mut h, 3.0);
    assert_eq!((layer_markers(&h), comp_markers(&h)), (vec![2.0], vec![3.0]));
}

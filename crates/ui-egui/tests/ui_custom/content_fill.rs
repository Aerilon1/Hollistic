//! The Content-Aware Fill panel's method row says what Generate runs. Hollistic
//! keeps only the classic methods (Object, Surface, Edge Blend); Object is the default.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::vec2;
use egui_kittest::Harness;
use serde_json::json;

fn shown(h: &Harness<'_, EffectcraftApp>) -> String {
    h.state().auto.find("contentFill.method").map(|e| e.label.clone()).unwrap_or_default()
}

#[test]
fn the_method_row_says_what_generate_runs() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Fill", "width": 320, "height": 180, "frameRate": 30, "duration": 2})).unwrap();
    s.execute("window.panel", json!({"panel": "contentAwareFill"})).unwrap();
    assert_eq!(s.state.content_fill.method, "object", "the default this row answers for");
    assert!(s.execute("contentFill.set", json!({"method": "generative"})).is_err(), "Generative Fill is gone");
    let mut h = Harness::builder().with_size(vec2(1200.0, 900.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(3);
    assert_eq!(shown(&h), "Object");
    for (method, row) in [("surface", "Surface"), ("edgeBlend", "Edge Blend"), ("object", "Object")] {
        h.state_mut().session.execute("contentFill.set", json!({"method": method})).unwrap();
        h.run_steps(2);
        assert_eq!(shown(&h), row, "{method}");
    }
    for id in
        ["contentFill.target", "contentFill.alphaExpansion", "contentFill.lighting", "contentFill.range", "contentFill.referenceLayer", "contentFill.generate"]
    {
        assert!(h.state().auto.find(id).is_some(), "{id}");
    }
    for id in ["contentFill.preview", "contentFill.model", "contentFill.fillArea", "contentFill.seed", "contentFill.quality"] {
        assert!(h.state().auto.find(id).is_none(), "{id}: a Generative Fill row");
    }
}

//! Line Darken, Line Thin and AI Matte are hidden (`effects::curation`: no Effect
//! menu row; the effects stay registered so old projects load and render); CAS Sharpen stays;
//! Window ▸ AI Engine is gone; YOLOv9 M and C are no detection models any more.

use serde_json::json;

#[test]
fn hidden_ai_effects_have_no_menu_rows_but_stay_registered() {
    let rows = effectcraft_engine::menus::entries();
    let applied: Vec<&str> =
        rows.iter().filter(|(_, e)| e.command == "effect.apply").filter_map(|(_, e)| e.params.get("effect").and_then(|v| v.as_str())).collect();
    use effectcraft_engine::effects::{ai_filters, ai_matte, curation};
    for id in [ai_filters::LINE_DARKEN_ID, ai_filters::LINE_THIN_ID, ai_matte::MATTE_ID] {
        assert!(!curation::offered(id), "{id} is offered");
        assert!(!applied.contains(&id), "{id} is still in a menu");
        assert!(effectcraft_engine::effects::find(id).is_some(), "{id} must stay registered for old projects");
    }
    assert!(curation::offered(ai_filters::SHARPEN_ID) && applied.contains(&ai_filters::SHARPEN_ID), "CAS Sharpen stays");
    assert!(!rows.iter().any(|(p, e)| p.first().is_some_and(|m| m == "Window") && e.label == "AI Engine"), "Window ▸ AI Engine is gone");
}

#[test]
fn only_yolov9_s_detects() {
    assert_eq!(effectcraft_ml_protocol::DETECT_MODELS, ["yolov9-s"]);
    let mut s = effectcraft_engine::Session::default();
    s.execute("comp.new", json!({"name": "D", "width": 16, "height": 16, "frameRate": 10, "duration": 1})).unwrap();
    s.execute("layer.newSolid", json!({"name": "S"})).unwrap();
    let e = s.execute("detect.run", json!({"model": "yolov9-m"})).unwrap_err().to_string();
    assert!(e.contains("unknown detection model") && e.contains("yolov9-s"), "{e}");
}

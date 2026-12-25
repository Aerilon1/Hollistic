//! The clip block (In / Out / Speed / fades / track) sits at the top of the
//! Inspector's scrolled settings list, under its Find a setting header. Drawn above the header it
//! took most of a short panel and left the settings list about 170 px at 1600×950.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::vec2;
use egui_kittest::Harness;
use serde_json::json;

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> [f32; 4] {
    h.state().auto.find(id).unwrap_or_else(|| panic!("{id} is registered")).rect
}

#[test]
fn the_clip_block_scrolls_with_the_settings() {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 640, "height": 360, "duration": 4})).unwrap();
    let solid = s.execute("layer.newSolid", json!({"name": "A", "color": "#e04020"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [solid]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 950.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().show_panel(PanelKind::EffectControls);
    h.run_steps(4);
    let panel = rect(&h, &format!("panel.{}", PanelKind::EffectControls.id()));
    let header = rect(&h, "effectControls.filter");
    let block = rect(&h, "clipInspector");
    // (The search field reaches a couple of points past the header line.)
    assert!(block[1] + 4.0 >= header[1] + header[3], "the clip block is under the header, in the list: block {block:?}, header {header:?}");
    // The list (everything under the header) gets nearly the whole panel.
    let list = panel[1] + panel[3] - (header[1] + header[3]);
    assert!(list > panel[3] * 0.8, "the settings list is {list} of the panel's {} px", panel[3]);
}

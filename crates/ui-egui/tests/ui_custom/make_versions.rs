//! Composition ▸ Make Versions… opens a dialog whose ratios and layer roles go to
//! `comp.makeVersions`.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let r = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).rect;
    pos2(r[0] + r[2] / 2.0, r[1] + r[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

#[test]
fn the_dialog_makes_the_versions_with_the_roles_picked() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Ad", "width": 1280, "height": 720, "duration": 2, "frameRate": 30})).unwrap();
    s.execute("layer.newSolid", json!({"name": "BG", "width": 1280, "height": 720})).unwrap();
    let logo = s.execute("layer.newSolid", json!({"name": "Logo", "width": 100, "height": 100})).unwrap()["layer"].as_u64().unwrap();
    let mut h = Harness::builder().with_size(vec2(1800.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(5);
    let master = h.state().session.active_comp_id().unwrap();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "comp.makeVersions", json!({})).unwrap();
    h.run_steps(4);
    // Three ratios and a role per layer, each control named.
    for i in 0..3 {
        let e = h.state().auto.find(&format!("dialog.versions.ratio.{i}")).unwrap_or_else(|| panic!("ratio {i}"));
        assert!(!e.label.is_empty());
    }
    assert!(h.state().auto.find(&format!("dialog.versions.role.{logo}")).is_some_and(|e| e.label == "Logo role"));
    click(&mut h, &format!("dialog.versions.role.{logo}"));
    click(&mut h, &format!("dialog.versions.role.{logo}.fit"));
    click(&mut h, "dialog.versions.ok");
    h.run_steps(3);
    let st = h.state();
    assert!(st.dialog.is_none(), "{:?}", st.ui.status);
    let ran: Vec<&str> = st.session.journal.iter().map(|(id, _)| id.as_str()).collect();
    assert!(ran.contains(&"comp.makeVersions"), "{ran:?}");
    let info = h.state_mut().session.execute("comp.versionsInfo", json!({"comp": master.0})).unwrap();
    assert_eq!(info["versions"].as_array().map(Vec::len), Some(3), "{info}");
    // The logo got its own place: the master's Version Controls null holds its sliders.
    let m = h.state().session.project.comp(master).unwrap();
    let null = m.layers.iter().find(|l| l.name == "Version Controls").expect("the controls null");
    let fx: Vec<&str> = null.effects().unwrap().groups().map(|g| g.name.as_str()).collect();
    assert!(fx.contains(&"Logo X") && fx.contains(&"BG Scale"), "the logo (picked) and the background (its default) have their own place: {fx:?}");
}

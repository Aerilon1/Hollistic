//! A composition's AI options (Fill frames, Upscale) through Composition Settings
//! (egui_kittest). the dialog's AI tab is gone; options a project or a script
//! set (`comp.settings {ai}`) are kept by OK, never turned off.

use effectcraft_engine::Session;
use effectcraft_engine::project::comp_ai::{Fill, FillQuality, Upscale};
use effectcraft_ui_egui::{Dialog, EffectcraftApp};
use egui::{Event, Modifiers, PointerButton, Pos2, pos2};
use egui_kittest::Harness;
use serde_json::json;

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Animation", "width": 1920, "height": 1080, "frameRate": 60, "duration": 4})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_step_dt(1.0 / 60.0).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    h
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.run_steps(1);
    h.input_mut().events.push(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    // The automation registry still holds the previous frame's elements: one more frame.
    h.run_steps(3);
}

fn open_settings(h: &mut Harness<'_, EffectcraftApp>) {
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "comp.settings", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().dialog, Some(Dialog::CompSettings));
}

#[test]
fn the_dialog_has_no_ai_tab_and_ok_keeps_the_options() {
    let mut h = harness();
    let r =
        h.state_mut().session.execute("comp.settings", json!({"ai": {"fill": "auto", "fillQuality": "good", "upscale": "render", "upscaleModel": "compact"}}));
    r.unwrap();
    let steps = h.state().session.history.undo.len();
    open_settings(&mut h);
    assert!(h.state().auto.find("dialog.comp.tab.basic").is_some());
    assert!(h.state().auto.find("dialog.comp.tab.ai").is_none(), "no AI tab");
    assert!(h.state().auto.elements.iter().all(|e| !e.id.starts_with("dialog.comp.ai.")));
    click(&mut h, "dialog.comp.ok");
    assert_eq!(h.state().dialog, None, "OK closes the dialog");
    assert!(h.state().session.history.undo.len() <= steps + 1);
    let ai = h.state().session.active_comp().and_then(|c| c.ai.clone()).expect("options kept");
    assert_eq!((ai.fill, ai.fill_quality, ai.upscale, ai.upscale_model.as_str()), (Fill::Auto, FillQuality::Good, Upscale::Off, "compact"));
}

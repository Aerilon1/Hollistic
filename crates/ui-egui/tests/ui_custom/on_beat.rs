//! Effects on the beat in the UI:
//! Flicker's Rate row reads and takes bpm.

use effectcraft_engine::Session;
use effectcraft_engine::effects::flicker;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::custom_fx_ui::{parse_rate, rate_text};
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn centre_of(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let ids: Vec<String> = h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).map(|e| e.id.clone()).collect();
    let e = h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).find(|e| e.id == id).unwrap_or_else(|| panic!("no {id}: {ids:?}"));
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.event(Event::PointerMoved(p));
    h.event(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn rate(s: &Session, lid: u64, fx: u64) -> (u64, f64) {
    let p = s.active_comp().unwrap().layer(LayerId(lid)).unwrap().effects().unwrap().find_group(fx).unwrap().prop("rate").unwrap().clone();
    (p.uid, p.value.as_f64())
}

/// The plan's case: typing "90 bpm" in Flicker's Rate stores 1.5 Hz; "4" stays Hz.
#[test]
fn typing_bpm_in_the_rate_row_stores_hz() {
    let _turn = crate::common::turn();
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "S", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    let fx = s.execute("effect.apply", json!({"layer": lid, "effect": flicker::ID})).unwrap()["effects"][0].as_u64().unwrap();
    s.state.selected_layers = vec![LayerId(lid)];
    s.state.selected_props = vec![(LayerId(lid), fx)];
    let (uid, hz) = rate(&s, lid, fx);
    assert_eq!(hz, 8.0);
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(1700.0, 1100.0)).build_eframe(|_| app);
    h.run_steps(6);
    for (typed, want) in [("90 bpm", 1.5), ("4", 4.0), ("120BPM", 2.0)] {
        let at = centre_of(&h, &format!("effectControls.prop.{uid}.value"));
        click(&mut h, at);
        h.event(Event::Text(typed.into()));
        h.step();
        h.event(Event::Key { key: Key::Enter, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
        h.run_steps(3);
        assert_eq!(rate(&h.state().session, lid, fx).1, want, "typed {typed:?}");
    }
}

/// The text and what is read from typing.
#[test]
fn the_rate_reads_in_hz_and_bpm() {
    assert_eq!(rate_text(2.0, 2), "2.00 Hz (120 bpm)");
    assert_eq!(rate_text(1.51, 2), "1.51 Hz (90.6 bpm)");
    assert_eq!(parse_rate("90 bpm"), Some(1.5));
    assert_eq!(parse_rate(" 2,5 Hz "), Some(2.5));
    assert_eq!(parse_rate("3"), Some(3.0));
    assert_eq!(parse_rate("fast"), None);
    assert_eq!(parse_rate("inf bpm"), None);
}

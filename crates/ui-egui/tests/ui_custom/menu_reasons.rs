//! Hovering a greyed row of the menu bar shows why it is greyed (the
//! command's own `enabled` text). UI logic only (no render).

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(vec2(1400.0, 900.0)).build_eframe(|_| EffectcraftApp::new(Session::default()));
    h.run_steps(3);
    h
}

fn title(h: &Harness<'_, EffectcraftApp>, menu: &str) -> Rect {
    let e = h.state().auto.find(&format!("menu.{menu}")).unwrap_or_else(|| panic!("no {menu} title")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click_at(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.event(Event::PointerMoved(p));
    h.event(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() });
    h.step();
    h.event(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() });
    h.run_steps(2);
}

/// Rest the pointer on the row whose label contains `row` past the tooltip delay.
fn rest_on(h: &mut Harness<'_, EffectcraftApp>, row: &str) {
    let at = h.query_by_label_contains(row).unwrap_or_else(|| panic!("no {row} row")).rect().center();
    h.event(Event::PointerMoved(at));
    h.run_steps(6);
}

/// Edit ▸ Undo ("Can't Undo") in a new session is greyed: resting on it shows "Nothing to undo.",
/// and nothing shows it before the pointer gets there.
#[test]
fn resting_on_a_greyed_menu_row_shows_why() {
    let mut h = harness();
    let why = effectcraft_ui_egui::menus::menu_disabled_reason(h.state(), "edit.undo").expect("Undo is greyed in a new session");
    assert_eq!(why, "Nothing to undo.", "the command's reason as a sentence");
    let edit = title(&h, "Edit");
    click_at(&mut h, edit.center());
    assert!(h.query_by_label(&why).is_none(), "no reason before the pointer is on the row");
    rest_on(&mut h, "Can't Undo");
    assert!(h.query_by_label(&why).is_some(), "the greyed Undo row shows why it is greyed");
}

/// The reason belongs to the row under the pointer: moving to another greyed row shows that row's
/// reason, not the first one's.
#[test]
fn the_reason_follows_the_pointer() {
    let mut h = harness();
    let undo = effectcraft_ui_egui::menus::menu_disabled_reason(h.state(), "edit.undo").expect("Undo is greyed");
    let redo = effectcraft_ui_egui::menus::menu_disabled_reason(h.state(), "edit.redo").expect("Redo is greyed");
    let edit = title(&h, "Edit");
    click_at(&mut h, edit.center());
    rest_on(&mut h, "Can't Undo");
    rest_on(&mut h, "Can't Redo");
    assert!(h.query_by_label(&redo).is_some(), "Redo's reason ({redo})");
    assert!(h.query_by_label(&undo).is_none(), "Undo's reason ({undo}) is gone");
}

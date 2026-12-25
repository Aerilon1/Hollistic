//! The Media Browser's path is a text field: Enter goes to the typed path (pasted
//! quotes removed), typing keeps the keyboard (End leaves the playhead alone), Escape cancels.

use std::sync::Arc;

use effectcraft_engine::{
    Session,
    media_browser::{Browser, Entry, VirtualTree},
};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Key, Modifiers, PointerButton, pos2};
use egui_kittest::Harness;
use serde_json::json;

struct Tree(VirtualTree);
impl Browser for Tree {
    fn home(&self) -> String {
        "/Media".into()
    }
    fn list(&self, dir: &str, only: bool) -> Result<Vec<Entry>, String> {
        self.0.list(dir, only)
    }
}

fn harness() -> Harness<'static, EffectcraftApp> {
    let mut tree = VirtualTree::default();
    tree.add_file("/Media/Clip.csv", "/files/clip.csv", 1, None);
    tree.add_file("/Media/Sub/Child.csv", "/files/child.csv", 1, None);
    tree.add_dir("/Elsewhere");
    let mut session = Session { browser: Some(Arc::new(Tree(tree))), ..Default::default() };
    session.prefs.general.language = "en".into();
    session.execute("comp.new", json!({"width": 64, "height": 36, "duration": 10})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_step_dt(1.0 / 60.0).build_eframe(|_| {
        let mut app = EffectcraftApp::new(session);
        app.ui.start_screen = false;
        app.show_page(effectcraft_ui_egui::dock::Page::MediaBrowser);
        app
    });
    h.run_steps(3);
    h
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("missing {id}"));
    let pos = pos2(e.rect[0] + 8.0, e.rect[1] + e.rect[3] / 2.0);
    h.input_mut().events.push(Event::PointerMoved(pos));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(2);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, key: Key) {
    for pressed in [true, false] {
        h.input_mut().events.push(Event::Key { key, physical_key: Some(key), pressed, repeat: false, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(2);
}

fn playhead(h: &Harness<'_, EffectcraftApp>) -> f64 {
    let s = &h.state().session;
    s.time_of(s.active_comp_id().unwrap()).seconds()
}

fn folder(h: &Harness<'_, EffectcraftApp>) -> Option<String> {
    h.state().session.state.media_browser.folder.clone()
}

#[test]
fn a_typed_path_and_enter_go_there_and_a_pasted_quoted_path_works() {
    let _turn = crate::common::turn();
    let mut h = harness();
    click(&mut h, "mediaBrowser.path");
    h.input_mut().events.push(Event::Key { key: Key::A, physical_key: Some(Key::A), pressed: true, repeat: false, modifiers: Modifiers::COMMAND });
    h.run_steps(2);
    h.input_mut().events.push(Event::Text("\"/Media/Sub\"".into()));
    h.run_steps(2);
    key(&mut h, Key::Enter);
    assert_eq!(folder(&h).as_deref(), Some("/Media/Sub"));
    assert!(h.state().auto.find("mediaBrowser.entry.Child.csv").is_some());
    // The field shows the new folder once it is not focused.
    assert_eq!(h.state().auto.find("mediaBrowser.path").map(|e| e.label.clone()).as_deref(), Some("/Media/Sub"));
}

#[test]
fn typing_in_the_path_keeps_the_keyboard_and_escape_cancels() {
    let _turn = crate::common::turn();
    let mut h = harness();
    // Without the field's focus End is the Go to End shortcut.
    key(&mut h, Key::End);
    assert!(playhead(&h) > 9.0, "End moves the playhead when no field has the keyboard: {}", playhead(&h));
    h.state_mut().session.execute("time.set", json!({"time": 1.0})).unwrap();
    h.run_steps(2);
    let before = playhead(&h);
    click(&mut h, "mediaBrowser.path");
    key(&mut h, Key::End);
    assert_eq!(playhead(&h), before, "End typed in the path field moved the playhead");
    h.input_mut().events.push(Event::Text("/Elsewhere".into()));
    h.run_steps(2);
    key(&mut h, Key::Escape);
    assert_eq!(folder(&h), None, "Escape leaves the folder where it was");
}

#[test]
fn tiles_are_smaller_and_a_row_holds_more_of_them() {
    let _turn = crate::common::turn();
    let h = harness();
    let a = h.state().auto.find("mediaBrowser.entry.Sub").expect("the Sub folder tile").rect;
    let b = h.state().auto.find("mediaBrowser.entry.Clip.csv").expect("the Clip.csv tile").rect;
    assert_eq!((a[2], a[3]), (104.0, 84.0), "a tile was 132 x 104 before 2568");
    // The docked panel is narrow: the second tile starts a row (92 px down), or sits 112 px to the right.
    let pitch = ((b[0] - a[0]).abs() - 112.0).abs() < 0.01 && (b[1] - a[1]).abs() < 0.01;
    let below = (b[0] - a[0]).abs() < 0.01 && ((b[1] - a[1]) - 92.0).abs() < 0.01;
    assert!(pitch || below, "tile pitch is 112 x 92: {a:?} {b:?}");
}

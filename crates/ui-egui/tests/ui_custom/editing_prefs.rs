//! Project Setup reads and writes Settings ▸ Editing, and an empty sequence says what
//! to do. Rendering tests: run them with `-- --test-threads=1`.

use effectcraft_engine::Session;
use effectcraft_engine::project::edit_sequence::RippleMode;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn has(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(id).is_some()
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn click_id(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    click(h, at);
}

fn open(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h
}

/// A project whose master sequence has no clips.
fn empty_sequence() -> Harness<'static, EffectcraftApp> {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    open(s)
}

#[test]
fn an_empty_sequence_shows_the_hint_with_import_and_new_title() {
    let mut h = empty_sequence();
    assert!(has(&h, "edit.emptyHint"), "the hint is drawn over an empty sequence");
    assert!(has(&h, "edit.emptyHint.import") && has(&h, "edit.emptyHint.title"));
    // New Title makes the first clip, and the hint goes.
    click_id(&mut h, "edit.emptyHint.title");
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), 1, "a title was added");
    h.run_steps(3);
    assert!(!has(&h, "edit.emptyHint"), "a sequence with a clip needs no hint");
    // Undoing it brings the hint back.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert!(has(&h, "edit.emptyHint"));
}

#[test]
fn a_classic_composition_is_an_empty_sequence_with_the_hint() {
    // A classic composition is a sequence on its tracks (it showed in the Layer view,
    // without the hint, before).
    let mut s = Session::default();
    s.execute("project.setup", json!({"kind": "comp", "name": "Comp", "width": 320, "height": 180, "frameRate": 30, "duration": 5})).unwrap();
    let h = open(s);
    assert!(has(&h, "edit.emptyHint"));
}

/// Project Setup starts from Settings ▸ Editing, and Create makes the sequence with those values.
#[test]
fn project_setup_starts_from_the_editing_prefs_and_creates_with_them() {
    let mut s = Session::default();
    s.execute("prefs.set", json!({"values": {"editing.videoTracks": 3, "editing.audioTracks": 1, "editing.ripple": "track", "editing.transitionS": 0.5}}))
        .unwrap();
    let mut h = open(s);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "app.projectSetup", json!({})).unwrap();
    h.run_steps(3);
    for id in ["edit.setup.videoTracks", "edit.setup.audioTracks", "edit.setup.ripple", "edit.setup.transition", "edit.setup.showAgain"] {
        assert!(has(&h, id), "{id}");
    }
    click_id(&mut h, "edit.setup.create");
    h.run_steps(3);
    let c = h.state().session.active_comp().unwrap();
    let e = c.edit.as_ref().expect("a sequence");
    assert_eq!((e.video_tracks.len(), e.audio_tracks.len(), e.ripple), (3, 1, RippleMode::Track));
    assert_eq!(e.default_transition, effectcraft_engine::time::Tick::from_seconds_f64(0.5));
    // Nothing the dialog didn't change was written back.
    assert_eq!(h.state().session.prefs.editing.video_tracks, 3);
}

/// Unticking "Show Project Setup for new projects" sets the preference, and File > New Project then
/// opens no dialog; the Settings page ticks it again.
#[test]
fn unticking_show_for_new_projects_sets_the_pref_and_new_project_opens_no_dialog() {
    let mut h = open(Session::default());
    let ctx = h.ctx.clone();
    assert!(h.state().session.prefs.editing.show_setup_for_new);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "app.projectSetup", json!({})).unwrap();
    h.run_steps(3);
    click_id(&mut h, "edit.setup.showAgain");
    assert!(!h.state().session.prefs.editing.show_setup_for_new, "the checkbox is the setting");
    assert_eq!(h.state().session.prefs.get("editing.showSetupForNew"), Some(json!(false)));
    click_id(&mut h, "edit.setup.cancel");
    assert!(!has(&h, "edit.setup.create"), "Cancel closed the dialog");
    // File > New Project: no dialog.
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.newProject", json!({})).unwrap();
    h.run_steps(4);
    assert!(!has(&h, "edit.setup.create"), "no Project Setup for a new project");
    // Back on: it opens again.
    h.state_mut().session.execute("prefs.set", json!({"key": "editing.showSetupForNew", "value": true})).unwrap();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.newProject", json!({})).unwrap();
    h.run_steps(4);
    assert!(has(&h, "edit.setup.create"), "Project Setup opens for a new project again");
}

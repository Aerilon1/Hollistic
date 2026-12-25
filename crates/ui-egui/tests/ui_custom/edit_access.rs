//! Chunk E: the Edit (track) timeline is reachable from the classic surface: the Timeline's
//! Edit | Layers switch, the Editing workspace, Project panel > New Sequence from Footage and
//! the Home screen's New Edit button.

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

fn harness_at(width: f32, s: Session) -> Harness<'static, EffectcraftApp> {
    let mut h = Harness::builder().with_size(vec2(width, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h
}

/// A plain composition with a layer on it (the classic Layer view).
fn plain_session() -> Session {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 24, "duration": 6})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; this tests a plain comp
    s.execute("layer.newSolid", json!({"name": "Solid", "color": "#406080"})).unwrap();
    s
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(2);
}

fn right_click_id(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    right_click(h, at);
}

fn edit_view(h: &Harness<'_, EffectcraftApp>) -> bool {
    effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state())
}

/// Window > Workspace > Editing docks the Timeline large under the viewer with Project and
/// Effect Controls; a sequence there shows the track timeline.
#[test]
fn the_editing_workspace_has_the_edit_surface() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let mut h = harness_at(1600.0, s);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.workspace", json!({"name": "Editing"})).unwrap();
    h.run_steps(4);
    assert_eq!(h.state().ui.workspace, "Editing");
    for p in [PanelKind::Timeline, PanelKind::Composition, PanelKind::Project, PanelKind::EffectControls] {
        assert!(h.state().ui.dock.is_visible(p), "{p:?} is visible in Editing");
    }
    assert!(edit_view(&h) && h.state().auto.find("edit.toolbar.ripple").is_some(), "the track timeline shows");
    // Taller than the Color workspace's Timeline (Default is gone).
    let editing_top = rect(&h, "edit.toolbar.export").min.y;
    h.state_mut().set_workspace("Color");
    h.run_steps(4);
    let color_top = rect(&h, "edit.toolbar.export").min.y;
    assert!(editing_top < color_top, "the Timeline starts higher up in Editing ({editing_top} vs {color_top})");
    // The menu lists it.
    let listed =
        effectcraft_engine::menus::entries().into_iter().any(|(_, e)| e.command == "window.workspace" && e.params.get("name") == Some(&json!("Editing")));
    assert!(listed, "Window > Workspace > Editing");
}

/// Right-clicking footage in the Project panel offers New Sequence from Footage, which builds the
/// sequence and opens it in Edit view in one undo step.
#[test]
fn project_panel_offers_new_sequence_from_footage() {
    let mut s = plain_session();
    let footage = Footage {
        kind: FootageKind::Video,
        path: "clip.mp4".into(),
        width: 64,
        height: 36,
        has_video: true,
        duration: effectcraft_engine::time::Tick::from_seconds_f64(2.0),
        ..Default::default()
    };
    let clip = std::sync::Arc::make_mut(&mut s.project).add_item("Clip.mp4", Default::default(), None, ItemKind::Footage(footage));
    let data = std::sync::Arc::make_mut(&mut s.project).add_item(
        "notes.csv",
        Default::default(),
        None,
        ItemKind::Footage(Footage { kind: FootageKind::Data, path: "notes.csv".into(), ..Default::default() }),
    );
    let mut h = harness_at(1600.0, s);
    // Data files can't be clips: no entry.
    right_click_id(&mut h, &format!("project.item.{}.name", data.0));
    assert!(h.query_by_label("New Timeline from Media").is_none());
    h.event(Event::Key { key: egui::Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    right_click_id(&mut h, &format!("project.item.{}.name", clip.0));
    let entry = h.query_by_label("New Timeline from Media").expect("the entry is in the menu").rect();
    let before: std::collections::BTreeSet<ItemId> = h.state().session.project.items.keys().copied().collect();
    let undo = h.state().session.history.undo.len();
    click(&mut h, entry.center());
    let new: Vec<ItemId> = h.state().session.project.items.keys().copied().filter(|i| !before.contains(i)).collect();
    assert_eq!(new.len(), 1, "one new item");
    let c = h.state().session.project.comp(new[0]).expect("a sequence");
    assert!(c.edit.is_some() && (c.width, c.height) == (64, 36) && c.layers.len() == 1);
    assert_eq!(h.state().session.active_comp_id(), Some(new[0]));
    assert!(edit_view(&h), "opened in Edit view");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
}

/// The Home screen's Custom size… button (beside Create project) opens Project Setup; Create makes
/// the sequence project and leaves Home.
#[test]
fn home_screen_new_edit_opens_project_setup() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Old", "kind": "comp"})).unwrap();
    let mut h = harness_at(1600.0, s);
    h.state_mut().ui.start_screen = true;
    h.run_steps(3);
    let (cp, ne) = (rect(&h, "home.create"), rect(&h, "home.app.projectSetup"));
    assert!(ne.min.x >= cp.max.x && ne.center().y > cp.min.y && ne.center().y < cp.max.y, "Custom size sits beside Create project");
    // Nothing unsaved, so the dialog opens straight away.
    click(&mut h, ne.center());
    assert!(h.state().auto.find("edit.setup.create").is_some(), "Project Setup is open");
    assert!(h.state().ui.start_screen, "Home stays until Create");
    // (The dialog's automation rects lag its first layout pass, so find the button by its label.)
    let create = h.query_by_label("Create").expect("the Create button").rect();
    click(&mut h, create.center());
    assert!(!h.state().ui.start_screen, "Create leaves Home");
    assert!(h.state().session.active_comp().unwrap().edit.is_some(), "a sequence project");
}

/// The Home screen's Create project button makes a sequence of the selected shape, size and frame
/// rate (16:9, 1080p, 30 fps to start with) and leaves Home.
#[test]
fn home_screen_create_project_makes_the_selected_sequence() {
    let mut h = harness_at(1600.0, Session::default());
    h.state_mut().ui.start_screen = true;
    h.run_steps(3);
    let vertical = rect(&h, "home.aspect.9:16");
    click(&mut h, vertical.center());
    let sixty = rect(&h, "home.rate.60");
    click(&mut h, sixty.center());
    let create = rect(&h, "home.create");
    click(&mut h, create.center());
    assert!(!h.state().ui.start_screen, "Create leaves Home");
    let c = h.state().session.active_comp().expect("a sequence is open");
    assert!(c.edit.is_some(), "an Edit-view sequence");
    assert_eq!((c.width, c.height), (1080, 1920));
    assert!((c.frame_rate.as_f64() - 60.0).abs() < 1e-6);
}

/// Project Setup's Background is sRGB, as the comp stores it: mid-grey `#808080`
/// typed in its picker makes a mid-grey background (egui's own button stored it as linear,
/// `#373737`).
#[test]
fn project_setup_background_is_srgb() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Old", "kind": "comp"})).unwrap();
    let mut h = harness_at(1600.0, s);
    h.state_mut().ui.start_screen = true;
    h.run_steps(3);
    let ne = rect(&h, "home.app.projectSetup");
    click(&mut h, ne.center());
    h.run_steps(2);
    let swatch = rect(&h, "edit.setup.background");
    click(&mut h, swatch.center());
    let hex = h.get_by_role_and_label(egui::accesskit::Role::TextInput, "#").rect().center();
    click(&mut h, hex);
    for pressed in [true, false] {
        h.event(Event::Key { key: egui::Key::A, physical_key: None, pressed, repeat: false, modifiers: Modifiers::COMMAND });
    }
    h.step();
    h.event(Event::Text("808080".into()));
    h.run_steps(3);
    let ok = h.get_by_label("OK").rect().center();
    click(&mut h, ok);
    let create = h.query_by_label("Create").expect("the Create button").rect();
    click(&mut h, create.center());
    let grey = 128.0 / 255.0;
    assert_eq!(h.state().session.active_comp().unwrap().background, [grey; 3]);
}

/// A stand-in for the media layer: any picked file is a 64×36 video.
struct AnyVideo;
impl effectcraft_engine::Importer for AnyVideo {
    fn probe(&self, path: &str) -> Result<Footage, String> {
        Ok(Footage {
            kind: FootageKind::Video,
            path: path.into(),
            width: 64,
            height: 36,
            has_video: true,
            duration: effectcraft_engine::time::Tick::from_seconds_f64(2.0),
            ..Default::default()
        })
    }
}

/// Click `button`, pick a file in the dialog and wait for what the import makes.
fn import_through(h: &mut Harness<'static, EffectcraftApp>, button: &str) {
    h.state_mut().session.importer = Some(std::sync::Arc::new(AnyVideo));
    h.state_mut().hooks.pick_files = Some(Box::new(|_| vec!["/m/clip.mp4".to_string()]));
    let at = rect(h, button).center();
    click(h, at);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while h.state().session.active_comp_id().is_none() {
        assert!(std::time::Instant::now() < deadline, "nothing came of the import");
        std::thread::sleep(std::time::Duration::from_millis(2));
        h.step();
    }
    let c = h.state().session.active_comp().expect("open");
    assert_eq!((c.width, c.height, c.layers.len()), (64, 36, 1));
}

/// Home's Import Footage tile makes a sequence matching the footage, in the Editing workspace, and leaves Home:
/// the background import used to look like a cancelled dialog and stayed on Home, with nothing made.
#[test]
fn home_import_footage_makes_a_matching_sequence_and_leaves_home() {
    let mut h = harness_at(1600.0, Session::default());
    h.state_mut().ui.start_screen = true;
    h.run_steps(3);
    import_through(&mut h, "home.file.import");
    assert!(!h.state().ui.start_screen, "Home closed");
    h.run_steps(3);
    assert!(h.state().session.active_comp().is_some_and(|c| c.edit.is_some()), "a sequence");
    assert!(edit_view(&h), "in Edit view");
    assert_eq!(h.state().ui.workspace, "Editing");
}

/// Cancelling the file dialog stays on Home.
#[test]
fn home_import_footage_cancelled_stays_on_home() {
    let mut h = harness_at(1600.0, Session::default());
    h.state_mut().ui.start_screen = true;
    h.run_steps(3);
    h.state_mut().hooks.pick_files = Some(Box::new(|_| vec![]));
    let at = rect(&h, "home.file.import").center();
    click(&mut h, at);
    assert!(h.state().ui.start_screen);
}

/// The empty viewer's New Composition From Footage does what it says (it only imported).
#[test]
fn empty_viewer_new_composition_from_footage_makes_it() {
    let mut h = harness_at(1600.0, Session::default());
    h.state_mut().ui.start_screen = false;
    h.run_steps(3);
    import_through(&mut h, "viewer.empty.import");
    // Every composition is a sequence now.
    assert!(h.state().session.active_comp().is_some_and(|c| c.edit.is_some() && c.layers.len() == 1), "a composition, as the button says");
}

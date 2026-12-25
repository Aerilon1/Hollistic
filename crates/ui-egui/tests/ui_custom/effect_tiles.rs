//! One click rule for the effect tiles, and labels and fields that read
//! whole: a double-click on a Titles tile adds one title (it
//! added two), a single click on a Transitions tile puts it on the selected clip's cut (it took a
//! double-click), an undirected transition's tile has no arrow ("Zoom In ←"), and the Clip
//! Inspector's In field is as wide as its timecode ("0:04:00:0").

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_engine::project::edit_sequence::{Direction, Transition, TransitionKind};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use effectcraft_ui_egui::panels::transitions_panel::Tile;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

type H = Harness<'static, EffectcraftApp>;

/// A sequence with solids A (0-4 s) and B (4-8 s) on V1, B selected, the playhead at 10 s, and
/// `panel` open. Frames 1/20 s apart, so two clicks a frame apart make a double-click.
fn harness(panel: &str) -> (H, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let solid = |s: &mut Session, time: f64| {
        s.execute("clip.addLayer", json!({"kind": "solid", "color": "#3080ff", "lane": 0, "time": time, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap()
    };
    solid(&mut s, 0.0);
    let b = solid(&mut s, 4.0);
    s.execute("layer.select", json!({"layers": [b]})).unwrap();
    s.execute("time.set", json!({"time": 10.0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(2400.0, 1400.0)).with_step_dt(0.05).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": panel})).unwrap();
    h.run_steps(6);
    (h, b)
}

fn rect(h: &H, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn press(h: &mut H, at: Pos2, pressed: bool) {
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.step();
}

/// A double-click on `id`: each press and release a frame of its own (0.05 s apart).
fn double_click(h: &mut H, id: &str) {
    let at = rect(h, id).center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        press(h, at, pressed);
    }
    settle(h);
}

/// A double-click whose two clicks land in one slow frame.
fn double_click_in_one_frame(h: &mut H, id: &str) {
    let at = rect(h, id).center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    settle(h);
}

/// Past egui's double-click delay (0.3 s), so the next click starts a new count.
fn settle(h: &mut H) {
    h.run_steps(10);
}

fn click(h: &mut H, id: &str) {
    let at = rect(h, id).center();
    h.event(Event::PointerMoved(at));
    h.step();
    press(h, at, true);
    press(h, at, false);
    settle(h);
}

fn layers(h: &H) -> usize {
    h.state().session.active_comp().unwrap().layers.len()
}

fn undo_len(h: &H) -> usize {
    h.state().session.history.undo.len()
}

#[test]
fn a_double_click_on_a_titles_tile_adds_one_title() {
    let _turn = crate::common::turn();
    let (mut h, _) = harness("titles");
    assert!(h.state().ui.dock.contains(PanelKind::EffectsPresets));
    let (n, steps) = (layers(&h), undo_len(&h));
    click(&mut h, "titles.tile.boxed");
    let per_title = layers(&h) - n;
    assert!(per_title >= 1 && undo_len(&h) == steps + 1, "{}", h.state().ui.status);
    double_click(&mut h, "titles.tile.boxed");
    assert_eq!((layers(&h), undo_len(&h)), (n + 2 * per_title, steps + 2), "one title, one undo step: {}", h.state().ui.status);
    double_click_in_one_frame(&mut h, "titles.tile.boxed");
    assert_eq!((layers(&h), undo_len(&h)), (n + 3 * per_title, steps + 3), "one more title: {}", h.state().ui.status);
}

#[test]
fn a_click_on_a_transitions_tile_puts_it_on_the_selected_clips_cut() {
    let _turn = crate::common::turn();
    let (mut h, b) = harness("transitions");
    let transition = |h: &H| h.state().session.active_comp().unwrap().layer(LayerId(b)).unwrap().clip.clone().and_then(|c| c.transition_in).map(|t| t.kind);
    assert_eq!(transition(&h), None);
    let steps = undo_len(&h);
    click(&mut h, "transitions.tile.dissolve");
    assert_eq!(transition(&h), Some(TransitionKind::Dissolve), "{}", h.state().ui.status);
    assert_eq!(undo_len(&h), steps + 1, "one undo step");
    double_click(&mut h, "transitions.tile.zoomIn");
    assert_eq!(transition(&h), Some(TransitionKind::ZoomIn), "{}", h.state().ui.status);
    assert_eq!(undo_len(&h), steps + 2, "one undo step for the double-click");
    assert!(h.state().auto.find("transitions.tile.zoomIn").is_some_and(|e| e.label == "Zoom In"), "no arrow on the tile's label");
}

#[test]
fn only_a_directed_transition_tile_has_an_arrow() {
    let tile = |kind, direction| Tile::Cut(Transition { kind, direction, ..Transition::default() });
    assert_eq!(tile(TransitionKind::ZoomIn, Direction::Left).name(), "Zoom In");
    assert_eq!(tile(TransitionKind::Spin, Direction::Left).name(), "Spin");
    assert_eq!(tile(TransitionKind::Push, Direction::Left).name(), format!("Push {}", Direction::Left.arrow()));
    for t in Tile::all() {
        if let Tile::Cut(c) = t
            && !c.kind.directed()
        {
            assert!(!t.name().contains(Direction::Left.arrow()), "{} has an arrow", t.name());
        }
    }
}

#[test]
fn the_inspector_in_field_shows_its_whole_timecode() {
    let _turn = crate::common::turn();
    let (mut h, _) = harness("transitions");
    h.state_mut().raise_panel(PanelKind::EffectControls);
    h.run_steps(6);
    let field = rect(&h, "clipInspector.in");
    let pad = h.ctx.global_style().spacing.button_padding.x;
    let font = effectcraft_ui_egui::theme::Tokens::mono(11.5);
    for text in ["0:04:00:07", "00:00:00:00"] {
        let width = h.ctx.fonts_mut(|f| f.layout_no_wrap(text.into(), font.clone(), egui::Color32::WHITE).size().x);
        assert!(width <= field.width() - 2.0 * pad, "{text} ({width}) is cut in a field {} wide", field.width());
    }
}

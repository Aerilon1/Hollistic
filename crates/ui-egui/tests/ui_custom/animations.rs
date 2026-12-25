//! Hollistic (In / Out animations): Window ▸ Animations lists a tile per preset on its In and Out
//! tabs, and a click puts the preset on the selected clip's edge (one undo step).

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_engine::project::edit_sequence::anim::PRESETS;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use egui::{Event, Modifiers, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// A sequence with one selected solid clip (1-5 s) and the Animations panel open.
fn harness() -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let id =
        s.execute("clip.addLayer", json!({"kind": "solid", "color": "#3080ff", "lane": 0, "time": 1.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [id]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(2400.0, 1400.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "animations"})).unwrap();
    h.run_steps(6);
    (h, id)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn anims(h: &Harness<'_, EffectcraftApp>, id: u64) -> (Option<String>, Option<String>) {
    let l = h.state().session.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
    let c = l.clip.unwrap();
    (c.anim_in.map(|a| a.preset), c.anim_out.map(|a| a.preset))
}

#[test]
fn the_panel_lists_the_presets_and_a_click_applies_one() {
    let (mut h, id) = harness();
    assert!(h.state().ui.dock.contains(PanelKind::Animations));
    for p in PRESETS {
        assert!(h.state().auto.find(&format!("animations.tile.{}", p.id)).is_some(), "no tile for {}", p.id);
    }
    let n = h.state().session.history.undo.len();
    click(&mut h, "animations.tile.slideFade.left");
    assert_eq!(h.state().session.history.undo.len(), n + 1, "one undo step: {}", h.state().ui.status);
    assert_eq!(anims(&h, id), (Some("slideFade.left".into()), None));
    let line = h.state().auto.find("animations.current").map(|e| e.label.clone()).unwrap_or_default();
    assert!(line.contains("Slide + Fade from Left"), "{line}");
    // The Out tab, then None there removes what it put on.
    click(&mut h, "animations.edge.out");
    click(&mut h, "animations.tile.zoomOut");
    assert_eq!(anims(&h, id), (Some("slideFade.left".into()), Some("zoomOut".into())));
    click(&mut h, "animations.tile.none");
    assert_eq!(anims(&h, id), (Some("slideFade.left".into()), None));
    // The Inspector shows the clip's In animation too.
    h.state_mut().raise_panel(PanelKind::EffectControls);
    h.run_steps(4);
    let shown = h.state().auto.find("clipInspector.animIn").map(|e| e.label.clone());
    assert_eq!(shown.as_deref(), Some("In Animation"));
}

/// The In / Out tabs, Auto length and the current line stay above the tiles'
/// scroll area: scrolled to the end of the tiles, the Out tab is still in the panel and a click
/// on it switches the tab (they scrolled away with the tiles).
#[test]
fn the_tabs_stay_in_the_panel_when_the_tiles_scroll() {
    use effectcraft_engine::project::edit_sequence::anim::Edge;
    let _turn = crate::common::turn();
    let (mut h, _) = harness();
    h.set_size(vec2(1600.0, 750.0));
    h.run_steps(4);
    let panel = rect(&h, &format!("panel.{}", PanelKind::Animations.id()));
    let first = rect(&h, "animations.tile.none");
    let at = first.center();
    h.event(Event::PointerMoved(at));
    h.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: vec2(0.0, -20000.0),
        modifiers: Modifiers::NONE,
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
    });
    h.run_steps(8);
    let moved = rect(&h, "animations.tile.none");
    assert!(moved.min.y < first.min.y - 50.0, "the tiles scrolled (the test needs a panel shorter than its tiles): {first:?} -> {moved:?} in {panel:?}");
    for id in ["animations.edge.in", "animations.edge.out", "animations.auto", "animations.current"] {
        assert!(panel.contains_rect(rect(&h, id)), "{id} {:?} left the panel {panel:?}", rect(&h, id));
    }
    click(&mut h, "animations.edge.out");
    assert_eq!(effectcraft_ui_egui::panels::animations_panel::state(&h.ctx).edge, Edge::Out);
}

/// The Clip Inspector's In popup shows every preset (it showed 6 of 23 and
/// scrolled): its last preset row is laid out whole, not clipped by the popup's scroll area.
#[test]
fn the_inspector_in_popup_shows_every_preset() {
    let _turn = crate::common::turn();
    let (mut h, _) = harness();
    h.state_mut().raise_panel(PanelKind::EffectControls);
    h.run_steps(4);
    click(&mut h, "clipInspector.animIn");
    h.run_steps(4);
    let widgets: Vec<egui::WidgetRect> =
        h.ctx.viewport_for(egui::ViewportId::ROOT, |v| v.prev_pass.widgets.layers().flat_map(|(_, w)| w.iter().copied()).collect());
    for p in [PRESETS.first().unwrap(), PRESETS.last().unwrap()] {
        let row = rect(&h, &format!("clipInspector.animIn.{}", p.id));
        let w = widgets
            .iter()
            .find(|w| (w.rect.min - row.min).length() < 0.5 && (w.rect.max - row.max).length() < 0.5)
            .unwrap_or_else(|| panic!("no widget for {}", p.id));
        assert!((w.interact_rect.height() - row.height()).abs() < 0.5, "{} is clipped by the popup: {:?} of {row:?}", p.id, w.interact_rect);
    }
}

#[test]
fn the_transitions_page_opens_the_panel() {
    let (mut h, _) = harness();
    h.state_mut().close_panel(PanelKind::Animations);
    h.run_steps(3);
    assert!(!h.state().ui.dock.contains(PanelKind::Animations));
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "transitions"})).unwrap();
    h.run_steps(4);
    click(&mut h, "transitions.animations");
    h.run_steps(3);
    assert!(h.state().ui.dock.contains(PanelKind::Animations));
}

//! The Transitions panel's tiles dropped onto Edit-view cuts and clip edges, the
//! opacity line, and Window ▸ Transitions.

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_engine::project::edit_sequence::{Direction, TransitionKind};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// Master sequence (30 s) with precomps A (0-4 s) and B (4-8 s) on V1 and the Transitions panel
/// open (a window big enough for every tile and toolbar entry to show).
fn harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let comp = |s: &mut Session, name: &str| {
        s.execute("comp.new", json!({"name": name, "width": 160, "height": 90, "frameRate": 30, "duration": 4, "open": false})).unwrap()["comp"]
            .as_u64()
            .unwrap()
    };
    let (a, b) = (comp(&mut s, "A"), comp(&mut s, "B"));
    s.execute("comp.open", json!({"comp": master})).unwrap();
    let la = s.execute("clip.add", json!({"item": a, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let lb = s.execute("clip.add", json!({"item": b, "lane": 0, "time": 4})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(2400.0, 1400.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().session.execute("window.panel", json!({"panel": "transitions"})).unwrap();
    h.run_steps(4);
    (h, la, lb)
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<(Rect, String)> {
    h.state().auto.find(id).map(|e| (Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])), e.label.clone()))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}")).0
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=16 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 16.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
}

/// Hollistic: the clip menu's Show Opacity Line (the toolbar toggle moved there), on clip `la`.
fn show_opacity_lines(h: &mut Harness<'_, EffectcraftApp>, la: u64) {
    let at = rect(h, &format!("edit.clip.{la}.video")).center();
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    let row = egui_kittest::kittest::Queryable::get_by_label(h, "Show Opacity Line").rect().center();
    h.event(Event::PointerMoved(row));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: row, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn clip(h: &Harness<'_, EffectcraftApp>, id: u64) -> effectcraft_engine::project::Layer {
    h.state().session.active_comp().unwrap().layer(LayerId(id)).unwrap().clone()
}

#[test]
fn the_panel_opens_from_the_window_menu() {
    // Transitions is a page of the Effects panel; its old name still opens it there.
    use effectcraft_ui_egui::dock::Page;
    use effectcraft_ui_egui::panels::pages::front;
    let (mut h, ..) = harness();
    assert!(h.state().ui.dock.contains(PanelKind::EffectsPresets));
    assert_eq!(front(&h.state().ui, PanelKind::EffectsPresets), Some(Page::Transitions));
    assert_eq!(PanelKind::from_name("transitions"), Some(PanelKind::EffectsPresets));
    h.state_mut().close_panel(PanelKind::EffectsPresets);
    h.run_steps(3);
    assert!(!h.state().ui.dock.contains(PanelKind::EffectsPresets));
    effectcraft_ui_egui::panels::pages::set_front(&mut h.state_mut().ui, Page::Effects);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "transitions"})).unwrap();
    h.run_steps(3);
    assert!(h.state().ui.dock.contains(PanelKind::EffectsPresets));
    assert_eq!(front(&h.state().ui, PanelKind::EffectsPresets), Some(Page::Transitions));
    assert!(find(&h, "transitions.tile.wipe.right").is_some() && find(&h, "transitions.tile.fadeIn").is_some());
}

#[test]
fn a_wipe_dropped_on_a_cut_is_one_undo_step() {
    let (mut h, _, lb) = harness();
    // The clips have no handles: the transition moves B, as before.
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let n = h.state().session.history.undo.len();
    let from = rect(&h, "transitions.tile.wipe.right").center();
    let bar = rect(&h, &format!("edit.clip.{lb}.video"));
    drag(&mut h, from, pos2(bar.min.x + 8.0, bar.center().y));
    assert_eq!(h.state().session.history.undo.len(), n + 1, "one undo step: {}", h.state().ui.status);
    let tr = clip(&h, lb).clip.and_then(|m| m.transition_in).expect("a transition");
    assert_eq!((tr.kind, tr.direction), (TransitionKind::Wipe, Direction::Right));
    h.run_steps(3);
    let label = find(&h, &format!("edit.transition.{lb}")).map(|e| e.1).unwrap_or_default();
    assert!(label.starts_with("Wipe → · "), "{label}");
}

#[test]
fn a_fade_in_dropped_on_a_clip_makes_a_fade() {
    let (mut h, la, _) = harness();
    let from = rect(&h, "transitions.tile.fadeIn").center();
    let bar = rect(&h, &format!("edit.clip.{la}.video"));
    drag(&mut h, from, bar.center());
    let f = clip(&h, la).clip.and_then(|m| m.fade_in).expect("a fade in");
    assert!((f.len.seconds() - 1.0).abs() < 1e-6, "the default length: {}", f.len.seconds());
    assert!(clip(&h, la).clip.and_then(|m| m.fade_out).is_none());
}

#[test]
fn the_opacity_line_drags_in_one_undo_step() {
    let (mut h, la, _) = harness();
    assert!(find(&h, &format!("edit.opacity.{la}")).is_none(), "off by default");
    show_opacity_lines(&mut h, la);
    let line = rect(&h, &format!("edit.opacity.{la}"));
    let bar = rect(&h, &format!("edit.clip.{la}.video"));
    let n = h.state().session.history.undo.len();
    let y50 = bar.max.y - 3.0 - (bar.height() - 6.0) * 0.5;
    drag(&mut h, line.center(), pos2(line.center().x, y50));
    assert_eq!(h.state().session.history.undo.len(), n + 1, "one undo step");
    let v = clip(&h, la).props.prop("transform/opacity").unwrap().value.clone();
    assert_eq!(v, effectcraft_engine::project::Value::Scalar(50.0));
}

/// The breadcrumb shows where a nested sequence sits (hidden at the top level); a crumb opens its comp.
#[test]
fn a_nested_sequence_shows_a_breadcrumb_that_opens_its_parent() {
    let (mut h, la, _) = harness();
    assert!(find(&h, "edit.breadcrumb.0").is_none(), "a top-level sequence has none");
    let master = h.state().session.active_comp_id().unwrap().0;
    let a = clip(&h, la).source.item().unwrap().0;
    let s = &mut h.state_mut().session;
    s.execute("sequence.convert", json!({"comp": a})).unwrap();
    s.execute("comp.open", json!({"comp": a})).unwrap();
    h.run_steps(4);
    let (r, name) = find(&h, "edit.breadcrumb.0").expect("the outer crumb");
    assert_eq!(name, "Master");
    assert_eq!(find(&h, "edit.breadcrumb.1").map(|e| e.1), Some("A".to_string()));
    h.event(Event::PointerMoved(r.center()));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: r.center(), button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    assert_eq!(h.state().session.active_comp_id().map(|c| c.0), Some(master));
}

/// The gap menu fills a gap with a black solid (the freeze row only with a clip before it).
#[test]
fn the_gap_menu_fills_a_gap() {
    let (mut h, _, lb) = harness();
    h.state_mut().session.execute("clip.move", json!({"layers": [lb], "delta": 2.0})).unwrap();
    h.run_steps(3);
    let bar = rect(&h, &format!("edit.clip.{lb}.video"));
    let at = pos2(bar.min.x - 20.0, bar.center().y);
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    assert!(egui_kittest::kittest::Queryable::query_by_label(&h, "Fill with Freeze Frame").is_some());
    let n = h.state().session.active_comp().unwrap().layers.len();
    egui_kittest::kittest::Queryable::get_by_label(&h, "Fill with Black Color Clip").click();
    h.run_steps(3);
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), n + 1, "a solid clip in the gap: {}", h.state().ui.status);
}

/// With Opacity Lines on, a clip's fade handle (top corner, where the line
/// sits at 100 %) still drags a fade: the line yields to the clip's own handles (it took every
/// drag across the bar's width).
#[test]
fn the_opacity_line_leaves_the_fade_handles_to_the_clip() {
    let (mut h, la, lb) = harness();
    show_opacity_lines(&mut h, la);
    let bar = rect(&h, &format!("edit.clip.{la}.video"));
    let line = rect(&h, &format!("edit.opacity.{la}"));
    assert!(line.min.x >= bar.min.x + 6.0 && line.max.x <= bar.max.x - 6.0, "clear of the edges: {line:?} in {bar:?}");
    let corner = pos2(bar.min.x + 2.0, bar.min.y + 3.0);
    drag(&mut h, corner, corner + vec2(60.0, 0.0));
    assert!(clip(&h, la).clip.and_then(|m| m.fade_in).is_some(), "the fade handle made a fade: {}", h.state().ui.status);
    assert_eq!(clip(&h, la).props.prop("transform/opacity").unwrap().value, effectcraft_engine::project::Value::Scalar(100.0));
    // The middle of the line still drags.
    let line = rect(&h, &format!("edit.opacity.{lb}"));
    let bar = rect(&h, &format!("edit.clip.{lb}.video"));
    let y50 = bar.max.y - 3.0 - (bar.height() - 6.0) * 0.5;
    drag(&mut h, line.center(), pos2(line.center().x, y50));
    assert_eq!(clip(&h, lb).props.prop("transform/opacity").unwrap().value, effectcraft_engine::project::Value::Scalar(50.0));
}

/// A precomp's waveform hash follows its footage (Replace Footage keeps the
/// item id, so the old waveform stayed).
#[test]
fn a_precomp_waveform_follows_replaced_footage() {
    use effectcraft_ui_egui::panels::waveform_comp::audio_hash;
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Inner", "width": 8, "height": 8, "frameRate": 30, "duration": 2})).unwrap();
    let inner = s.active_comp_id().unwrap();
    let foot = s
        .edit("footage", None, |p, _| {
            let f = effectcraft_engine::project::Footage {
                path: "a.wav".into(),
                has_audio: true,
                duration: effectcraft_engine::time::Tick::from_seconds_f64(2.0),
                ..Default::default()
            };
            Ok(p.add_item("a.wav", effectcraft_engine::color::Label::Red, None, effectcraft_engine::project::ItemKind::Footage(f)))
        })
        .unwrap();
    s.execute("layer.addItem", json!({"item": foot.0})).unwrap();
    let h0 = audio_hash(&s.project, inner);
    s.edit("replace", None, |p, _| {
        if let Some(effectcraft_engine::project::ItemKind::Footage(f)) = p.item_mut(foot).map(|i| &mut i.kind) {
            f.path = "b.wav".into();
        }
        Ok(())
    })
    .unwrap();
    assert!(h0.is_some());
    assert_ne!(audio_hash(&s.project, inner), h0, "another file: another waveform");
}

/// Window ▸ Titles is a panel of its own; a style's tile puts the style's linked text
/// and shape clips on the timeline in one undo step.
#[test]
fn the_titles_panel_opens_by_command_and_a_tile_adds_a_style() {
    let (mut h, ..) = harness();
    assert_eq!(PanelKind::from_name("titles"), Some(PanelKind::EffectsPresets));
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "titles"})).unwrap();
    h.run_steps(4);
    assert!(h.state().ui.dock.contains(PanelKind::EffectsPresets));
    let styles = h.state_mut().session.execute("titles.styles", json!({})).unwrap();
    let first = styles[0]["id"].as_str().unwrap().to_string();
    let tile = rect(&h, &format!("titles.tile.{first}")).center();
    let before = h.state().session.active_comp().unwrap().layers.len();
    let steps = h.state().session.history.undo.len();
    h.event(Event::PointerMoved(tile));
    h.step();
    h.event(Event::PointerButton { pos: tile, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: tile, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(4);
    assert!(h.state().session.active_comp().unwrap().layers.len() > before, "{}", h.state().ui.status);
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
}

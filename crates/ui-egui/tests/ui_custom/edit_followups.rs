//! The Edit timeline's follow-ups: a layer marker's Colour on a clip bar, Delete in
//! Effect Controls and after a Shift-click, the first audio track's drop outline and the bars' hover
//! tips. These draw the viewer, so they take turns (`render_turn`).

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn render_turn() -> std::sync::MutexGuard<'static, ()> {
    crate::common::turn()
}

const FPS: f64 = 30.0;

struct Ids {
    /// "A" (4 s) on V1 at 0 s and on V2 at 6 s.
    clip_a: u64,
    clip_b: u64,
    /// The Project panel's precomp "B" (4 s).
    item_b: u64,
}

fn harness() -> (Harness<'static, EffectcraftApp>, Ids) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let mut comp = |name: &str| {
        s.execute("comp.new", json!({"name": name, "width": 160, "height": 90, "frameRate": FPS, "duration": 4, "open": false})).unwrap()["comp"]
            .as_u64()
            .unwrap()
    };
    let (item_a, item_b) = (comp("A"), comp("B"));
    s.execute("comp.open", json!({"comp": master})).unwrap();
    let clip_a = s.execute("clip.add", json!({"item": item_a, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let clip_b = s.execute("clip.add", json!({"item": item_a, "lane": 1, "time": 6})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, Ids { clip_a, clip_b, item_b })
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<(Rect, String)> {
    h.state().auto.find(id).map(|e| (Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])), e.label.clone()))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}")).0
}

/// Screen x of comp time `t` (the ruler's automation label carries "start,pps").
fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

fn press_and_move(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.run_steps(2);
}

fn release(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(5);
}

fn click_with(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, modifiers: Modifiers) {
    h.event(Event::ModifiersChanged(modifiers));
    h.step();
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.run_steps(3);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        egui_kittest::kittest::Queryable::query_by_label(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn layer_count(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.active_comp().unwrap().layers.len()
}

fn ran(h: &Harness<'_, EffectcraftApp>, command: &str) -> bool {
    h.state().session.journal.iter().any(|(c, _)| c == command)
}

/// Item 6: right-clicking a layer marker's tab on a clip bar offers Colour, then the labels, and a
/// pick sets the marker's label (`markers.set`).
#[test]
fn right_clicking_a_layer_markers_tab_sets_its_colour() {
    let _turn = render_turn();
    let (mut h, ids) = harness();
    h.state_mut().session.execute("markers.set", json!({"layer": ids.clip_a, "new": true, "time": 1.0, "comment": "On the clip"})).unwrap();
    h.run_steps(3);
    let tab = rect(&h, &format!("edit.clip.{}.marker.0", ids.clip_a)).center();
    right_click(&mut h, tab);
    menu_pick(&mut h, &["Color", "Red"]);
    let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(ids.clip_a)).unwrap().clone();
    assert_eq!(l.markers[0].label, effectcraft_engine::color::Label::Red);
    assert_eq!(l.markers[0].comment, "On the clip", "only the colour changed");
}

/// Item 7: Delete with Effect Controls focused and nothing selected inside a clip removes no clip
/// and records no undo step; the Timeline's Delete still does.
#[test]
fn delete_in_effect_controls_removes_no_clip() {
    let _turn = render_turn();
    let (mut h, ids) = harness();
    h.state_mut().session.execute("layer.select", json!({"layers": [ids.clip_a]})).unwrap();
    h.state_mut().ui.focused = PanelKind::EffectControls;
    h.run_steps(2);
    let steps = h.state().session.history.undo.len();
    key(&mut h, Key::Delete);
    assert_eq!(layer_count(&h), 2, "both clips are still there");
    assert_eq!(h.state().session.history.undo.len(), steps, "no undo step");
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.run_steps(2);
    key(&mut h, Key::Delete);
    assert_eq!(layer_count(&h), 1, "over the Timeline Delete removes the selected clip");
}

/// Item 8: a property selected before a Shift-click on a clip no longer sends the Timeline's Delete
/// to `edit.clear`: it is `clip.delete`.
#[test]
fn a_shift_click_on_a_clip_drops_the_selected_property_so_delete_removes_clips() {
    let _turn = render_turn();
    let (mut h, ids) = harness();
    let s = &mut h.state_mut().session;
    s.execute("layer.select", json!({"layers": [ids.clip_a]})).unwrap();
    s.execute("prop.select", json!({"layer": ids.clip_a, "path": "transform/opacity"})).unwrap();
    assert!(!s.state.selected_props.is_empty());
    h.run_steps(2);
    let b = rect(&h, &format!("edit.clip.{}.video", ids.clip_b)).center();
    click_with(&mut h, b, Modifiers::SHIFT);
    assert!(h.state().session.state.selected_props.is_empty(), "the clip pick dropped the property");
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.run_steps(2);
    key(&mut h, Key::Delete);
    assert!(ran(&h, "clip.delete") && !ran(&h, "edit.clear"), "Delete was the Edit view's");
    assert_eq!(layer_count(&h), 0);
}

/// Item 9: with no audio track yet, the outline of the first audio track a drop would make starts
/// below the divider, not right under the last video track.
#[test]
fn the_first_audio_tracks_drop_outline_starts_below_the_divider() {
    let _turn = render_turn();
    let (mut h, ids) = harness();
    // (A loaded sequence can have none; `tracks.delete` keeps one.)
    let master = h.state().session.active_comp_id().unwrap();
    h.state_mut()
        .session
        .edit("No audio tracks", None, |proj, _| {
            if let Some(e) = proj.comp_mut(master).and_then(|c| c.edit.as_mut()) {
                e.audio_tracks.clear();
            }
            Ok(())
        })
        .unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("edit.track.a.0").is_none(), "no audio track left");
    let from = rect(&h, &format!("project.item.{}.name", ids.item_b)).center();
    let last = rect(&h, "edit.track.v.0");
    let to = pos2(x_of(&h, 12.0), last.max.y + last.height() * 0.7);
    press_and_move(&mut h, from, to);
    let (ghost, _) = find(&h, "edit.dropGhost").expect("an outline while the item is over the place of the first audio track");
    let divider = rect(&h, "edit.divider");
    assert!(ghost.min.y >= divider.max.y - 0.5, "the outline {ghost:?} starts below the divider {divider:?}");
    release(&mut h, to);
}

/// Item 10: the tip of a transition on a clip bar is shown (its automation id is registered while
/// the pointer is over it), not hidden under the lanes.
#[test]
fn a_transitions_hover_tip_is_shown_over_the_lanes() {
    let _turn = render_turn();
    let (mut h, ids) = harness();
    let c = h.state_mut().session.execute("clip.add", json!({"item": ids.item_b, "lane": 0, "time": 4})).unwrap()["layer"].as_u64().unwrap();
    // The clips have no handles: the transition moves the later clips, as before.
    h.state_mut().session.execute("clip.transition", json!({"layer": c, "length": 1.0, "ripple": true})).unwrap();
    h.state_mut().ui.timeline.pps = Some(150.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(4);
    let tr = rect(&h, &format!("edit.transition.{c}"));
    assert!(h.state().auto.find(&format!("edit.clip.{c}.barTip")).is_none(), "no tip away from the transition");
    h.event(Event::PointerMoved(tr.center()));
    h.run_steps(3);
    let (_, tip) = find(&h, &format!("edit.clip.{c}.barTip")).expect("the transition's tip while the pointer is over it");
    assert!(tip.starts_with("Dissolve"), "{tip}");
}

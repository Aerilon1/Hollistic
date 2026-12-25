//! Edit mode's track timeline driven with real pointer and key events (egui_kittest):
//! drops from the Project panel, moving with snapping, trimming, fade handles, S to split,
//! Delete with ripple, and the Edit / Layers view switch.

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_engine::project::edit_sequence::RippleMode;
use effectcraft_ui_egui::EffectcraftApp;
#[allow(unused_imports)]
use effectcraft_ui_egui::dock::WorkspaceExt as _;
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::NodeT as _;
use serde_json::json;

const FPS: f64 = 30.0;

/// Master sequence (30 s) with precomps "A" and "B" (4 s each) in the Project panel; A placed at
/// 0 s on V1.
fn harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let a = s.execute("comp.new", json!({"name": "A", "width": 160, "height": 90, "frameRate": FPS, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    let b = s.execute("comp.new", json!({"name": "B", "width": 160, "height": 90, "frameRate": FPS, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    s.execute("clip.add", json!({"item": a, "lane": 0, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, a, b)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, modifiers: Modifiers) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::ModifiersChanged(modifiers));
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers });
    h.run_steps(3);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key, modifiers: Modifiers) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers });
    h.step();
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(2);
}

/// (in, out) seconds of the clips of precomp `item`, by in point.
fn spans(h: &Harness<'_, EffectcraftApp>, item: u64) -> Vec<(f64, f64)> {
    let c = h.state().session.active_comp().unwrap();
    let mut v: Vec<(f64, f64)> =
        c.layers.iter().filter(|l| l.source.item().map(|i| i.0) == Some(item)).map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    v
}

fn near(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1.0 / FPS + 1e-6
}

fn clip_rect(h: &Harness<'_, EffectcraftApp>, item: u64, nth: usize) -> Rect {
    let c = h.state().session.active_comp().unwrap();
    let mut ls: Vec<_> = c.layers.iter().filter(|l| l.source.item().map(|i| i.0) == Some(item)).collect();
    ls.sort_by_key(|l| l.in_point);
    let id = ls[nth].id.0;
    rect(h, &format!("edit.clip.{id}.video"))
}

/// Screen x of comp time `t` (the ruler's automation label carries "start,pps").
fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    e.rect[0] + 6.0 + ((t - start) * pps) as f32
}

#[test]
fn the_timeline_shows_tracks_and_clips() {
    let (h, a, _) = harness();
    assert!(effectcraft_ui_egui::panels::edit_timeline::edit_view(h.state()));
    for id in ["edit.toolbar.ripple", "edit.track.v.0", "edit.track.v.1", "edit.track.a.0", "edit.track.v.0.off", "edit.track.a.0.solo"] {
        assert!(h.state().auto.find(id).is_some(), "{id}");
    }
    let r = clip_rect(&h, a, 0);
    assert!(r.width() > 20.0);
    assert!(rect(&h, "edit.track.v.0").y_range().contains(r.center().y), "A sits on V1");
}

#[test]
fn project_items_drop_onto_a_track_at_the_pointer() {
    let (mut h, _, b) = harness();
    let item = rect(&h, &format!("project.item.{b}.name")).center();
    let v2 = rect(&h, "edit.track.v.1");
    let to = pos2(x_of(&h, 10.0), v2.center().y);
    drag(&mut h, item, to, Modifiers::NONE);
    let s = spans(&h, b);
    assert_eq!(s.len(), 1, "{s:?}");
    assert!(near(s[0].0, 10.0) && near(s[0].1, 14.0), "{s:?}");
    let l = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(b)).unwrap().clone();
    assert_eq!(l.clip.unwrap().video, Some(1), "on V2");
}

#[test]
fn dragging_moves_snaps_and_trims() {
    let (mut h, a, _) = harness();
    // Move A right by ~5 s.
    let r = clip_rect(&h, a, 0);
    let from = r.center();
    let dx = x_of(&h, 5.0) - x_of(&h, 0.0);
    drag(&mut h, from, from + vec2(dx, 0.0), Modifiers::NONE);
    let s = spans(&h, a);
    assert!(near(s[0].0, 5.0), "{s:?}");
    // One undo step for the whole drag.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert!(near(spans(&h, a)[0].0, 0.0));
    // Snap: the playhead at 7 s; dropping the clip's start 3 px short lands exactly on it.
    h.state_mut().session.execute("time.set", json!({"time": 7.0})).unwrap();
    h.run_steps(2);
    let r = clip_rect(&h, a, 0);
    let dx = x_of(&h, 7.0) - x_of(&h, 0.0) - 3.0;
    drag(&mut h, r.center(), r.center() + vec2(dx, 0.0), Modifiers::NONE);
    assert_eq!(spans(&h, a)[0].0, 7.0, "snapped to the playhead");
    // Trim the out edge 1 s shorter.
    let r = clip_rect(&h, a, 0);
    let edge = pos2(r.max.x - 2.0, r.center().y + 6.0);
    let dx = x_of(&h, 1.0) - x_of(&h, 0.0);
    drag(&mut h, edge, edge - vec2(dx, 0.0), Modifiers::SHIFT);
    let s = spans(&h, a);
    assert!(near(s[0].1, 10.0), "{s:?}");
}

#[test]
fn the_corner_handle_makes_a_fade() {
    let (mut h, a, _) = harness();
    let r = clip_rect(&h, a, 0);
    let corner = pos2(r.min.x + 2.0, r.min.y + 3.0);
    let dx = x_of(&h, 1.0) - x_of(&h, 0.0);
    drag(&mut h, corner, corner + vec2(dx, 0.0), Modifiers::SHIFT);
    let c = h.state().session.active_comp().unwrap();
    let l = c.layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).unwrap();
    let f = l.clip.as_ref().unwrap().fade_in.expect("a fade in");
    assert!(near(f.len.seconds(), 1.0), "{}", f.len.seconds());
    assert_eq!(l.props.prop("transform/opacity").unwrap().keys.len(), 2, "baked into Opacity keys");
}

#[test]
fn s_splits_and_delete_ripples() {
    let (mut h, a, b) = harness();
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 4})).unwrap();
    h.state_mut().session.execute("time.set", json!({"time": 2.0})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    // Focus the timeline (click empty track space past the clips), then S.
    let v1 = rect(&h, "edit.track.v.0");
    let at = pos2(x_of(&h, 20.0), v1.center().y);
    click(&mut h, at);
    h.state_mut().session.execute("time.set", json!({"time": 2.0})).unwrap();
    h.run_steps(1);
    key(&mut h, Key::S, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 2, "split at the playhead: {:?}", spans(&h, a));
    // Ripple on; select A's first half and press Delete: everything after closes up.
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    h.run_steps(1);
    let first = clip_rect(&h, a, 0);
    click(&mut h, first.center());
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(spans(&h, a), vec![(0.0, 2.0)], "A's second half moved to 0");
    assert_eq!(spans(&h, b), vec![(2.0, 6.0)], "B followed");
    assert_eq!(h.state().session.active_comp().unwrap().edit.as_ref().unwrap().ripple, RippleMode::Track);
}

/// A plain drag of the seam between touching clips only trims the clip whose
/// edge it grabbed (Ripple Off); the Rolling Edit tool rolls (both move); Ctrl stretches.
#[test]
fn the_seam_trims_the_roll_tool_rolls_and_ctrl_stretches() {
    let (mut h, a, b) = harness();
    // B overwrites A's last 2 s: A keeps 2 s of source past the cut; B has none before it.
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 2})).unwrap();
    h.run_steps(2);
    assert_eq!(spans(&h, a), vec![(0.0, 2.0)]);
    let r = clip_rect(&h, a, 0);
    let seam = pos2(r.max.x - 4.0, r.center().y + 8.0); // A's out edge (B, drawn on top, owns the last 3 px)
    let dx = x_of(&h, 1.0) - x_of(&h, 0.0);
    // A plain drag 1 s right trims A's out point only: it stops at its neighbour, nothing moves.
    drag(&mut h, seam, seam + vec2(dx, 0.0), Modifiers::SHIFT);
    assert_eq!(spans(&h, a), vec![(0.0, 2.0)], "A stays at the neighbour");
    assert!(near(spans(&h, b)[0].0, 2.0) && near(spans(&h, b)[0].1, 6.0), "B did not move: {:?}", spans(&h, b));
    // With the Rolling Edit tool the same drag rolls the cut: A longer, B shorter.
    h.state_mut().session.execute("timeline.editTool", json!({"tool": "roll"})).unwrap();
    h.run_steps(2);
    drag(&mut h, seam, seam + vec2(dx, 0.0), Modifiers::SHIFT);
    assert!(near(spans(&h, a)[0].1, 3.0), "{:?}", spans(&h, a));
    assert!(near(spans(&h, b)[0].0, 3.0) && near(spans(&h, b)[0].1, 6.0), "{:?}", spans(&h, b));
    // Back to Select: dragging the seam left trims A alone, B stays where it is.
    h.state_mut().session.execute("timeline.editTool", json!({"tool": "select"})).unwrap();
    h.run_steps(2);
    let r = clip_rect(&h, a, 0);
    let seam = pos2(r.max.x - 4.0, r.center().y + 8.0); // A's out edge (B, drawn on top, owns the last 3 px)
    drag(&mut h, seam, seam - vec2(dx * 0.5, 0.0), Modifiers::SHIFT);
    assert!(near(spans(&h, a)[0].1, 2.5), "{:?}", spans(&h, a));
    assert!(near(spans(&h, b)[0].0, 3.0) && near(spans(&h, b)[0].1, 6.0), "{:?}", spans(&h, b));
    // Ctrl-drag B's out edge 3 s further: B is slowed to fill 6 s.
    let r = clip_rect(&h, b, 0);
    let edge = pos2(r.max.x - 2.0, r.center().y + 8.0);
    drag(&mut h, edge, edge + vec2(dx * 3.0, 0.0), Modifiers::COMMAND | Modifiers::SHIFT);
    let l = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(b)).unwrap().clone();
    assert!(near(l.out_point.seconds(), 9.0), "{}", l.out_point.seconds());
    assert!((l.stretch - 200.0).abs() < 2.0, "{}", l.stretch);
}

/// Split a clip, Ripple Off, drag the right half's in point 1 s right: the left
/// half's out point and every other clip's position are unchanged (it used to roll the cut).
#[test]
fn dragging_a_cut_trims_only_that_side() {
    let (mut h, a, b) = harness();
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 4})).unwrap();
    h.state_mut().session.execute("clip.split", json!({"layers": [], "time": 2.0})).unwrap();
    h.run_steps(2);
    assert_eq!(spans(&h, a), vec![(0.0, 2.0), (2.0, 4.0)]);
    let r = clip_rect(&h, a, 1);
    let edge = pos2(r.min.x + 1.0, r.center().y + 8.0);
    let dx = x_of(&h, 1.0) - x_of(&h, 0.0);
    drag(&mut h, edge, edge + vec2(dx, 0.0), Modifiers::SHIFT);
    let s = spans(&h, a);
    assert_eq!(s[0], (0.0, 2.0), "the left half is unchanged: {s:?}");
    assert!(near(s[1].0, 3.0) && near(s[1].1, 4.0), "the right half's in point moved: {s:?}");
    assert!(near(spans(&h, b)[0].0, 4.0) && near(spans(&h, b)[0].1, 8.0), "{:?}", spans(&h, b));
}

/// The toolbar's current time is a field: a click types a time (Enter jumps there), and
/// the viewer's current time opens Go to Time.
#[test]
fn the_current_time_can_be_typed() {
    let (mut h, _, _) = harness();
    let at = rect(&h, "edit.timecode").center();
    click(&mut h, at);
    h.event(Event::Text("0:00:12:00".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    assert!(near(h.state().session.time().seconds(), 12.0), "{}", h.state().session.time().seconds());
    assert!(h.state().auto.find("form.field.timecode").is_none());
    let at = rect(&h, "viewer.timecode").center();
    click(&mut h, at);
    assert!(h.state().auto.find("form.field.timecode").is_some(), "Go to Time");
}

/// Zoomed in, the time scroll bar runs from the start to the end, a scrub held past the
/// left end of the lanes scrolls back to the start, and a playhead moved off screen brings the
/// view with it.
#[test]
fn the_view_scrolls_to_the_start_and_follows_the_playhead() {
    let (mut h, _, _) = harness();
    h.state_mut().ui.timeline.pps = Some(200.0);
    h.state_mut().ui.timeline.start = 10.0;
    h.run_steps(2);
    let bar = rect(&h, "edit.timeline.hscroll");
    assert!(bar.width() > 100.0, "{bar:?}");
    // Scrub from the middle of the ruler to the track headers and hold there.
    let ruler = rect(&h, "edit.ruler");
    let from = ruler.center();
    let to = pos2(ruler.min.x - 60.0, ruler.center().y);
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=6 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 6.0)));
        h.step();
    }
    for _ in 0..200 {
        h.step();
        if h.state().ui.timeline.start <= 0.0 {
            break;
        }
    }
    h.run_steps(2);
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    assert_eq!(h.state().ui.timeline.start, 0.0);
    assert_eq!(h.state().session.time().seconds(), 0.0);
    // A time set elsewhere (Go to Time, the Layer view, playback) off screen: the view follows.
    h.state_mut().session.execute("time.set", json!({"time": 25.0})).unwrap();
    h.run_steps(3);
    let tl = &h.state().ui.timeline;
    let span = (rect(&h, "edit.ruler").width() - 6.0 - 10.0) as f64 / 200.0;
    assert!(tl.start < 25.0 && 25.0 < tl.start + span, "start {} span {span}", tl.start);
}

/// The edge autoscroll stops where the time scroll bar ends: with the view already at the
/// end of the sequence, an edge held there kept moving the drag's anchor as if the view still
/// scrolled, so it no longer followed the pointer when it came back.
#[test]
fn an_edge_held_at_the_end_of_the_view_still_follows_the_pointer() {
    let (mut h, a, _) = harness();
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).unwrap().id.0;
    h.state_mut().session.execute("clip.move", json!({"layers": [id], "delta": 20.0})).unwrap();
    h.state_mut().ui.timeline.pps = Some(100.0);
    h.state_mut().ui.timeline.start = 30.0;
    h.run_steps(3);
    let start = h.state().ui.timeline.start;
    assert!(start > 10.0 && start < 20.0, "the view at the end of the sequence: {start}");
    // Take A's in edge (20 s) to the right end of the lanes, hold it there, bring it back to 22 s.
    let r = clip_rect(&h, a, 0);
    let from = pos2(r.min.x + 2.0, r.center().y + 6.0);
    let end = pos2(rect(&h, "edit.timeline.hscroll").max.x - 4.0, from.y);
    let back = pos2(x_of(&h, 22.0), from.y);
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::SHIFT));
    for k in 1..=6 {
        h.event(Event::PointerMoved(from + (end - from) * (k as f32 / 6.0)));
        h.step();
    }
    h.run_steps(30);
    assert_eq!(h.state().ui.timeline.start, start, "no further to scroll");
    for k in 1..=6 {
        h.event(Event::PointerMoved(end + (back - end) * (k as f32 / 6.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: back, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::SHIFT });
    h.run_steps(3);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    let s = spans(&h, a);
    assert!(near(s[0].0, 22.0) && near(s[0].1, 24.0), "the in edge under the pointer: {s:?}");
}

/// The ids of precomp `item`'s clips, by in point.
fn clip_ids(h: &Harness<'_, EffectcraftApp>, item: u64) -> Vec<u64> {
    let c = h.state().session.active_comp().unwrap();
    let mut ls: Vec<_> = c.layers.iter().filter(|l| l.source.item().map(|i| i.0) == Some(item)).collect();
    ls.sort_by_key(|l| l.in_point);
    ls.iter().map(|l| l.id.0).collect()
}

/// Dragging a selection on V1 and V2 down a track moves neither (the clip on V1 stayed
/// while the other moved onto it and overwrote it), and the drag keeps the arrangement after.
#[test]
fn a_selection_on_two_tracks_moves_as_one() {
    let (mut h, a, b) = harness();
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 1, "time": 0})).unwrap();
    let ids: Vec<u64> = clip_ids(&h, a).into_iter().chain(clip_ids(&h, b)).collect();
    h.state_mut().session.execute("layer.select", json!({"layers": ids})).unwrap();
    h.run_steps(2);
    let from = clip_rect(&h, b, 0).center();
    let to = pos2(from.x, rect(&h, "edit.track.v.0").center().y);
    let lane = |h: &Harness<'_, EffectcraftApp>, id: u64| {
        h.state().session.active_comp().unwrap().layers.iter().find(|l| l.id.0 == id).and_then(|l| l.clip.as_ref()).and_then(|c| c.video)
    };
    // Down onto V1 and back up to V2 in one drag: nothing moves (the drag counted the refused
    // track change as made, so coming back moved both up a track).
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for p in (1..=6).map(|k| from + (to - from) * (k as f32 / 6.0)).chain((1..=6).map(|k| to + (from - to) * (k as f32 / 6.0))) {
        h.event(Event::PointerMoved(p));
        h.step();
    }
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_eq!((lane(&h, ids[0]), lane(&h, ids[1])), (Some(0), Some(1)));
    // A plain drag down: refused as a whole too.
    drag(&mut h, from, to, Modifiers::NONE);
    assert_eq!((lane(&h, ids[0]), lane(&h, ids[1])), (Some(0), Some(1)));
    assert_eq!((spans(&h, a), spans(&h, b)), (vec![(0.0, 4.0)], vec![(0.0, 4.0)]));
}

/// A trim drag that takes a transition's overlap away clears the transition when it
/// stops (it stayed as inert metadata: only a move's drop settled).
///
/// The timeline can no longer make this trim by hand: the in edge of a clip with a
/// transition belongs to the transition handle, and the outgoing clip's out edge lies under the
/// later clip (which draws and hits on top). So the drag's commands are sent as the timeline sends
/// them (merged steps, then the drop's `resolve`); the Clip Inspector's typed In / Out is the
/// UI route (`clip_inspector`).
#[test]
fn a_trim_drag_clears_the_transition_it_took_the_overlap_from() {
    let (mut h, a, b) = harness();
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 4})).unwrap();
    let id = clip_ids(&h, b)[0];
    let first = clip_ids(&h, a)[0];
    // The clips have no handles: the transition moves the later clips, as before.
    h.state_mut().session.execute("clip.transition", json!({"layer": id, "length": 1.0, "ripple": true})).unwrap();
    h.run_steps(2);
    assert_eq!((spans(&h, a), spans(&h, b)), (vec![(0.0, 4.0)], vec![(3.0, 7.0)]));
    let has_transition = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layers.iter().find(|l| l.id.0 == id).unwrap().clip.as_ref().unwrap().transition_in.is_some()
    };
    // The out edge of the outgoing clip dragged 1.5 s left, in steps (each delta is the step's own).
    let key = "drag.trim.test";
    for d in [-0.5, -0.5, -0.5] {
        h.state_mut().session.execute("clip.trim", json!({"layers": [first], "edge": "out", "delta": d, "merge": key})).unwrap();
        assert!(has_transition(&h), "a step keeps the transition while the drag lasts");
    }
    assert!(near(spans(&h, a)[0].1, 2.5), "{:?}", spans(&h, a));
    // The drop.
    h.state_mut().session.execute("clip.trim", json!({"layers": [first], "edge": "out", "delta": 0, "resolve": true, "merge": key})).unwrap();
    assert!(!has_transition(&h), "the overlap is gone: so is the transition");
    assert_eq!(spans(&h, b), vec![(3.0, 7.0)], "the incoming clip did not move");
}

/// A clip dragged across a locked track still follows the pointer in time (the
/// refused track change refused the whole step, so the clip stuck while over the locked track).
#[test]
fn a_drag_over_a_locked_track_still_moves_in_time() {
    let (mut h, a, _) = harness();
    h.state_mut().session.execute("tracks.set", json!({"index": 1, "locked": true})).unwrap();
    h.run_steps(2);
    let from = clip_rect(&h, a, 0).center();
    let to = pos2(from.x + (x_of(&h, 6.0) - x_of(&h, 0.0)), rect(&h, "edit.track.v.1").center().y);
    drag(&mut h, from, to, Modifiers::NONE);
    let s = spans(&h, a);
    assert!(near(s[0].0, 6.0), "{s:?}");
    let c = h.state().session.active_comp().unwrap();
    let lane = c.layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).and_then(|l| l.clip.as_ref()).and_then(|m| m.video);
    assert_eq!(lane, Some(0), "it stays off the locked track");
}

// ---- A2 Edit-mode features (2026-10-12)

fn time(h: &Harness<'_, EffectcraftApp>) -> f64 {
    h.state().session.time().seconds()
}

fn set_time(h: &mut Harness<'_, EffectcraftApp>, t: f64) {
    h.state_mut().session.execute("time.set", json!({"time": t})).unwrap();
    h.run_steps(2);
}

/// Precomp B (4 s) placed on track `lane` at `t`; its layer id.
fn add_b(h: &mut Harness<'_, EffectcraftApp>, b: u64, lane: u64, t: f64) -> u64 {
    let id = h.state_mut().session.execute("clip.add", json!({"item": b, "lane": lane, "time": t})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    id
}

/// In Edit view `[` / `]` trim the selected clip to the playhead, Shift+] ripple-trims,
/// and Up / Down step through the edit points.
#[test]
fn brackets_trim_to_the_playhead_and_up_down_step_through_edits() {
    let (mut h, a, b) = harness();
    add_b(&mut h, b, 0, 6.0);
    let r = clip_rect(&h, a, 0);
    click(&mut h, r.center());
    set_time(&mut h, 1.0);
    key(&mut h, Key::OpenBracket, Modifiers::NONE);
    assert_eq!(spans(&h, a), vec![(1.0, 4.0)]);
    set_time(&mut h, 3.0);
    key(&mut h, Key::CloseBracket, Modifiers::ALT);
    assert_eq!(spans(&h, a), vec![(1.0, 3.0)]);
    // B selected, Shift+] at 8 s: its tail goes (ripple), nothing after it.
    let r = clip_rect(&h, b, 0);
    click(&mut h, r.center());
    set_time(&mut h, 8.0);
    key(&mut h, Key::CloseBracket, Modifiers::SHIFT);
    assert_eq!(spans(&h, b), vec![(6.0, 8.0)]);
    // Up / Down: edit points (the start, A's 1 and 3 s, B's 6 and 8 s).
    set_time(&mut h, 0.0);
    let mut seen = vec![];
    for _ in 0..4 {
        key(&mut h, Key::ArrowDown, Modifiers::NONE);
        seen.push(time(&h));
    }
    assert_eq!(seen, vec![1.0, 3.0, 6.0, 8.0]);
    key(&mut h, Key::ArrowUp, Modifiers::NONE);
    assert_eq!(time(&h), 6.0);
    assert_eq!(spans(&h, b), vec![(6.0, 8.0)], "Up / Down didn't nudge the clip");
}

/// Alt+Right / Alt+Shift+Right nudge the selected clip 1 / 10 frames; M adds a
/// marker at the playhead in Edit view.
#[test]
fn alt_arrows_nudge_clips_and_m_adds_a_marker() {
    let (mut h, a, _) = harness();
    let r = clip_rect(&h, a, 0);
    click(&mut h, r.center());
    set_time(&mut h, 2.0);
    key(&mut h, Key::ArrowRight, Modifiers::ALT);
    assert!((spans(&h, a)[0].0 - 1.0 / FPS).abs() < 1e-9, "{:?}", spans(&h, a));
    key(&mut h, Key::ArrowRight, Modifiers::ALT | Modifiers::SHIFT);
    assert!((spans(&h, a)[0].0 - 11.0 / FPS).abs() < 1e-9, "{:?}", spans(&h, a));
    key(&mut h, Key::ArrowLeft, Modifiers::ALT | Modifiers::SHIFT);
    key(&mut h, Key::ArrowLeft, Modifiers::ALT);
    assert_eq!(spans(&h, a), vec![(0.0, 4.0)]);
    key(&mut h, Key::M, Modifiers::NONE);
    let m: Vec<f64> = h.state().session.active_comp().unwrap().markers.iter().map(|m| m.time.seconds()).collect();
    assert_eq!(m, vec![2.0]);
}

/// Ctrl+C / Ctrl+V copy the selected clip and paste it at the playhead on its track;
/// Ctrl+Shift+V inserts (the clip under the playhead splits, the rest moves right).
#[test]
fn copy_and_paste_land_at_the_playhead_and_ctrl_shift_v_inserts() {
    let (mut h, a, _) = harness();
    let r = clip_rect(&h, a, 0);
    click(&mut h, r.center());
    h.event(Event::Copy);
    h.step();
    let copied: Vec<String> = h
        .output()
        .platform_output
        .commands
        .iter()
        .filter_map(|c| match c {
            egui::OutputCommand::CopyText(t) => Some(t.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(copied, ["Hollistic: 1 layer"], "the system clipboard is filled, so Ctrl+V sends a paste event");
    h.run_steps(1);
    set_time(&mut h, 10.0);
    h.event(Event::Paste(String::new()));
    h.run_steps(2);
    assert_eq!(spans(&h, a), vec![(0.0, 4.0), (10.0, 14.0)]);
    set_time(&mut h, 2.0);
    h.event(Event::ModifiersChanged(Modifiers::COMMAND | Modifiers::SHIFT));
    h.step();
    h.event(Event::Paste(String::new()));
    h.run_steps(2);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    assert_eq!(spans(&h, a), vec![(0.0, 2.0), (2.0, 6.0), (6.0, 8.0), (14.0, 18.0)]);
}

/// Ctrl-dragging from empty track space selects the clips the box touches; a plain
/// drag there still scrubs.
#[test]
fn ctrl_drag_on_empty_space_selects_a_box() {
    let (mut h, a, b) = harness();
    let bid = add_b(&mut h, b, 1, 2.0);
    let aid = clip_ids(&h, a)[0];
    let from = pos2(x_of(&h, 20.0), rect(&h, "edit.track.v.0").center().y);
    let to = pos2(x_of(&h, 1.0), rect(&h, "edit.track.v.1").center().y);
    drag(&mut h, from, to, Modifiers::COMMAND);
    let mut sel: Vec<u64> = h.state().session.state.selected_layers.iter().map(|l| l.0).collect();
    sel.sort();
    let mut want = vec![aid, bid];
    want.sort();
    assert_eq!(sel, want);
    assert_eq!((spans(&h, a), spans(&h, b)), (vec![(0.0, 4.0)], vec![(2.0, 6.0)]), "nothing moved");
    drag(&mut h, from, to, Modifiers::NONE);
    assert!(near(time(&h), 1.0), "a plain drag scrubs: {}", time(&h));
}

/// A click in the gap between two clips selects it, and Delete closes it.
#[test]
fn a_clicked_gap_closes_with_delete() {
    let (mut h, a, b) = harness();
    add_b(&mut h, b, 0, 6.0);
    let at = pos2(x_of(&h, 5.0), rect(&h, "edit.track.v.0").center().y);
    click(&mut h, at);
    assert!(h.state().auto.find("edit.gap").is_some(), "the gap shows as selected");
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!((spans(&h, a), spans(&h, b)), (vec![(0.0, 4.0)], vec![(4.0, 8.0)]));
}

/// An effect dropped from Effects & Presets onto a clip is applied to that clip.
#[test]
fn an_effect_dropped_on_a_clip_applies_to_it() {
    let (mut h, a, _) = harness();
    let at = clip_rect(&h, a, 0).center();
    egui::DragAndDrop::set_payload(&h.ctx, effectcraft_ui_egui::panels::DragPayload::Effect("ec.blur.gaussian".into()));
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let id = clip_ids(&h, a)[0];
    let c = h.state().session.active_comp().unwrap();
    let l = c.layers.iter().find(|l| l.id.0 == id).unwrap();
    assert!(l.effects().is_some_and(|fx| fx.groups().next().is_some()), "the clip has the effect");
}

/// A marker drags along the ruler, and a ruler scrub snaps the playhead to a clip edge
/// (Shift scrubs freely).
#[test]
fn ruler_markers_drag_and_the_playhead_snaps_to_edges() {
    let (mut h, a, _) = harness();
    h.state_mut().session.execute("comp.addMarker", json!({"time": 10.0})).unwrap();
    h.run_steps(2);
    let ruler = rect(&h, "edit.ruler");
    let y = ruler.center().y;
    let (m0, m1) = (pos2(x_of(&h, 10.0), y), pos2(x_of(&h, 15.0), y));
    drag(&mut h, m0, m1, Modifiers::NONE);
    let m: Vec<f64> = h.state().session.active_comp().unwrap().markers.iter().map(|m| m.time.seconds()).collect();
    assert_eq!(m.len(), 1);
    assert!(near(m[0], 15.0), "{m:?}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(h.state().session.active_comp().unwrap().markers[0].time.seconds(), 10.0, "one undo step");
    // Scrub to 3 px short of A's out point (4 s): the playhead lands on it.
    let (from, to) = (pos2(x_of(&h, 20.0), y), pos2(x_of(&h, 4.0) - 3.0, y));
    drag(&mut h, from, to, Modifiers::NONE);
    assert_eq!(time(&h), 4.0, "snapped to the clip's end");
    let _ = a;
    drag(&mut h, from, to, Modifiers::SHIFT);
    assert!(time(&h) < 4.0, "Shift scrubs freely: {}", time(&h));
}

/// Up / Down go to edit points only over the Timeline: with the Project panel
/// or Effect Controls focused they did too (upstream's arrows do nothing there).
#[test]
fn up_down_go_to_edit_points_only_over_the_timeline() {
    let (mut h, _, _) = harness();
    set_time(&mut h, 0.0);
    for p in [effectcraft_ui_egui::dock::PanelKind::Project, effectcraft_ui_egui::dock::PanelKind::EffectControls] {
        h.state_mut().ui.focused = p;
        key(&mut h, Key::ArrowDown, Modifiers::NONE);
        assert_eq!(time(&h), 0.0, "{p:?}");
    }
    h.state_mut().ui.focused = effectcraft_ui_egui::dock::PanelKind::Timeline;
    key(&mut h, Key::ArrowDown, Modifiers::NONE);
    assert_eq!(time(&h), 4.0);
}

// ---------------------------------------------------------------- A3

fn shuttle_rate(h: &Harness<'_, EffectcraftApp>) -> i64 {
    effectcraft_ui_egui::panels::edit_shuttle::rate(h.state(), &h.ctx)
}

/// L plays forward (again: 2×, 4×, silent above 1×), J backwards, K stops with the
/// playhead where it is; K held with L steps a frame. Layer view keeps J / K / L.
#[test]
fn j_k_l_shuttle_in_edit_view() {
    let (mut h, _, _) = harness();
    h.state_mut().ui.focused = effectcraft_ui_egui::dock::PanelKind::Timeline;
    set_time(&mut h, 1.0);
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 1);
    assert!(h.state().playback.playing);
    let plan = h.state().playback.plan.unwrap();
    assert_eq!((plan.step, plan.fps), (1, FPS));
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 2);
    let plan = h.state().playback.plan.unwrap();
    assert_eq!((plan.step, plan.fps, plan.audio), (2, 2.0 * FPS, false), "2x: every 2nd frame, silent");
    key(&mut h, Key::L, Modifiers::NONE);
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 4, "4x at most");
    std::thread::sleep(std::time::Duration::from_millis(50));
    h.run_steps(2);
    let at = time(&h);
    key(&mut h, Key::K, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 0);
    assert!(!h.state().playback.playing);
    assert!(time(&h) >= at - 1e-9 && time(&h) >= 1.0, "K leaves the playhead where it is ({} vs {at})", time(&h));
    // J: backwards from 20 s (the harness clock runs faster than the wall clock).
    set_time(&mut h, 20.0);
    key(&mut h, Key::J, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), -1);
    assert!(!h.state().playback.playing, "no preview (silent)");
    h.run_steps(2);
    let back = time(&h);
    assert!(back < 20.0 && back > 0.0, "it went backwards: {back}");
    key(&mut h, Key::J, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), -2);
    key(&mut h, Key::K, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 0);
    let stopped = time(&h);
    std::thread::sleep(std::time::Duration::from_millis(40));
    h.run_steps(2);
    assert_eq!(time(&h), stopped, "stopped");
    // K held + L: one frame on.
    set_time(&mut h, 1.0);
    h.event(Event::Key { key: Key::K, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    key(&mut h, Key::L, Modifiers::NONE);
    h.event(Event::Key { key: Key::K, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
    assert!(near(time(&h), 1.0 + 1.0 / FPS) && time(&h) > 1.0, "{}", time(&h));
    assert_eq!(shuttle_rate(&h), 0);
    // Layer view: L reveals levels, J / K go to keyframes: no shuttle.
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap(); // A plain comp (the Layer view before)
    h.run_steps(2);
    for k in [Key::L, Key::J, Key::K] {
        key(&mut h, k, Modifiers::NONE);
        assert_eq!(shuttle_rate(&h), 0, "{k:?}");
        assert!(!h.state().playback.playing, "{k:?}");
    }
}

/// L at 1× plays at Preview Resolution ▸ Adaptive as a preview does (1920
/// follow-up 1: the shuttle built its own playback without it); 2× / 4× keep the viewer's scale.
#[test]
fn shuttle_at_1x_plays_at_adaptive() {
    let (mut h, _, _) = harness();
    h.state_mut().ui.focused = effectcraft_ui_egui::dock::PanelKind::Timeline;
    set_time(&mut h, 1.0);
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 1);
    let cid = h.state().session.active_comp_id().map(|c| c.0);
    assert!(h.state().playback.adaptive.as_ref().is_some_and(|a| Some(a.comp) == cid), "1x: Adaptive for the playing comp");
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 2);
    assert!(h.state().playback.adaptive.is_none(), "2x: not yet");
    key(&mut h, Key::K, Modifiers::NONE);
    // A preset at Full: no Adaptive at 1x either.
    let sc = h.state().session.prefs.preview.current.id();
    h.state_mut().session.execute("playback.settings.set", json!({"shortcut": sc, "resolution": "full"})).unwrap();
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 1);
    assert!(h.state().playback.adaptive.is_none(), "Full: the preset's resolution");
}

/// Ctrl+Alt-drag slides a clip between its neighbours (they trim), one undo step.
#[test]
fn ctrl_alt_drag_slides_a_clip() {
    let (mut h, a, b) = harness();
    let s = &mut h.state_mut().session;
    let la = h_layer(s, a);
    s.execute("clip.trim", json!({"layers": [la], "edge": "out", "delta": -1.0})).unwrap();
    let b1 = s.execute("clip.add", json!({"item": b, "lane": 0, "time": 3.0})).unwrap()["layer"].as_u64().unwrap();
    let b2 = s.execute("clip.add", json!({"item": b, "lane": 0, "time": 7.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("clip.trim", json!({"layers": [b2], "edge": "in", "delta": 1.0})).unwrap();
    s.execute("clip.move", json!({"layers": [b2], "delta": -1.0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    assert_eq!(spans(&h, a), vec![(0.0, 3.0)]);
    assert_eq!(spans(&h, b), vec![(3.0, 7.0), (7.0, 10.0)]);
    let steps = h.state().session.history.undo.len();
    let r = clip_rect(&h, b, 0);
    let dx = x_of(&h, 0.5) - x_of(&h, 0.0);
    drag(&mut h, r.center(), r.center() + vec2(dx, 0.0), Modifiers::COMMAND | Modifiers::ALT);
    let s = spans(&h, b);
    assert!(near(spans(&h, a)[0].1, 3.5) && near(s[0].0, 3.5) && near(s[0].1, 7.5) && near(s[1].0, 7.5) && near(s[1].1, 10.0), "{:?} {s:?}", spans(&h, a));
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(spans(&h, b), vec![(3.0, 7.0), (7.0, 10.0)]);
    let _ = b1;
}

fn h_layer(s: &Session, item: u64) -> u64 {
    s.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(item)).unwrap().id.0
}

/// A Project item Alt-dropped on a clip replaces its source (the clip stays where it
/// is); the clip menu's Replace with Selected Project Item does the same.
#[test]
fn alt_drop_and_the_clip_menu_replace_a_clip() {
    let (mut h, a, b) = harness();
    let id = h_layer(&h.state().session, a);
    let item = rect(&h, &format!("project.item.{b}.name")).center();
    let to = clip_rect(&h, a, 0).center();
    drag(&mut h, item, to, Modifiers::ALT);
    let c = h.state().session.active_comp().unwrap();
    assert_eq!(c.layers.iter().filter(|l| l.clip.is_some()).count(), 1, "no new clip");
    let l = c.layer(effectcraft_engine::project::LayerId(id)).unwrap();
    assert_eq!(l.source.item().map(|i| i.0), Some(b));
    assert_eq!((l.in_point.seconds(), l.out_point.seconds()), (0.0, 4.0));
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.state_mut().session.execute("project.select", json!({"items": [b]})).unwrap();
    h.run_steps(2);
    let at = clip_rect(&h, a, 0).center();
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    egui_kittest::kittest::Queryable::get_by_label(&h, "Replace with Selected Project Item").click();
    h.run_steps(3);
    let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(id)).unwrap().clone();
    assert_eq!(l.source.item().map(|i| i.0), Some(b));
}

/// Footage whose frames wait for `GATE` (or 20 s), so a test can see the timeline drawing while
/// they decode.
static GATE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct Gate;
impl effectcraft_engine::render::FootageSource for Gate {
    fn frame(
        &self,
        _: effectcraft_engine::project::ItemId,
        _: &effectcraft_engine::project::Footage,
        _: effectcraft_engine::time::Tick,
    ) -> Option<std::sync::Arc<effectcraft_engine::render::Image>> {
        for _ in 0..2000 {
            if GATE.load(std::sync::atomic::Ordering::SeqCst) {
                let mut img = effectcraft_engine::render::Image::new(64, 36);
                for y in 0..36 {
                    for x in 0..64 {
                        img.set(x, y, [1.0, 0.2, 0.2, 1.0]);
                    }
                }
                return Some(std::sync::Arc::new(img));
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        None
    }
}

struct Movies;
impl effectcraft_engine::Importer for Movies {
    fn probe(&self, path: &str) -> std::result::Result<effectcraft_engine::project::Footage, String> {
        Ok(effectcraft_engine::project::Footage {
            path: path.to_string(),
            kind: effectcraft_engine::project::FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: effectcraft_engine::time::FrameRate::FPS_30,
            duration: effectcraft_engine::time::Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A video clip's filmstrip asks for its visible frames off the UI thread (a few at a
/// time, drawing never waits for them), shows them once decoded, and the cache stays bounded.
#[test]
fn video_clips_show_a_filmstrip_without_blocking() {
    use effectcraft_ui_egui::panels::edit_thumbs::{MAX_JOBS, MAX_THUMBS, stats};
    let mut s = Session { footage: std::sync::Arc::new(Gate), importer: Some(std::sync::Arc::new(Movies)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/thumbs/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(2);
    // The footage file doesn't exist: dismiss the missing-footage notice.
    h.state_mut().dialog = None;
    let t0 = std::time::Instant::now();
    h.run_steps(6);
    assert!(t0.elapsed() < std::time::Duration::from_secs(10), "drawing waited for the frames");
    let st = stats(&h.ctx);
    assert!(st.requested >= 1 && st.pending >= 1 && st.pending <= MAX_JOBS && st.ready == 0, "{st:?}");
    GATE.store(true, std::sync::atomic::Ordering::SeqCst);
    for _ in 0..300 {
        if stats(&h.ctx).ready >= 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        h.run_steps(1);
    }
    let st = stats(&h.ctx);
    assert!(st.ready >= 2 && st.entries <= MAX_THUMBS, "{st:?}");
}

/// Footage counting what the filmstrip asks of it: thumbnails, and full frames read
/// on the filmstrip's own threads (the viewer's renders read frames too, on theirs).
static THUMBS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static STRIP_FRAMES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

struct Counting;
impl Counting {
    fn img() -> std::sync::Arc<effectcraft_engine::render::Image> {
        std::sync::Arc::new(effectcraft_engine::render::Image::new(64, 36))
    }
    fn on_strip_thread() -> bool {
        std::thread::current().name() == Some("edit-thumb")
    }
}
impl effectcraft_engine::render::FootageSource for Counting {
    fn frame(
        &self,
        _: effectcraft_engine::project::ItemId,
        _: &effectcraft_engine::project::Footage,
        _: effectcraft_engine::time::Tick,
    ) -> Option<std::sync::Arc<effectcraft_engine::render::Image>> {
        if Self::on_strip_thread() {
            STRIP_FRAMES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        Some(Self::img())
    }
    fn frame_reduced(
        &self,
        item: effectcraft_engine::project::ItemId,
        f: &effectcraft_engine::project::Footage,
        t: effectcraft_engine::time::Tick,
        _: u8,
    ) -> Option<std::sync::Arc<effectcraft_engine::render::Image>> {
        self.frame(item, f, t)
    }
    fn thumbnail_at(
        &self,
        _: effectcraft_engine::project::ItemId,
        _: &effectcraft_engine::project::Footage,
        _: effectcraft_engine::time::Tick,
        max_side: u32,
    ) -> Option<std::sync::Arc<effectcraft_engine::render::Image>> {
        assert!(max_side >= 16, "a column's size: {max_side}");
        THUMBS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Some(Self::img())
    }
}

/// The filmstrip reads thumbnails (decoded small, off the playback path), never
/// full frames.
#[test]
fn filmstrips_read_thumbnails_not_playback_frames() {
    use effectcraft_ui_egui::panels::edit_thumbs::stats;
    let mut s = Session { footage: std::sync::Arc::new(Counting), importer: Some(std::sync::Arc::new(Movies)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/thumbs/counted.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(2);
    h.state_mut().dialog = None;
    for _ in 0..300 {
        if stats(&h.ctx).ready >= 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
        h.run_steps(1);
    }
    let st = stats(&h.ctx);
    assert!(st.ready >= 2, "{st:?}");
    assert!(THUMBS.load(std::sync::atomic::Ordering::SeqCst) as u64 >= st.ready as u64, "every filmstrip frame is a thumbnail");
    assert_eq!(STRIP_FRAMES.load(std::sync::atomic::Ordering::SeqCst), 0, "no full frame read for the filmstrip");
}

/// The in corner of a clip with a transition offers no fade-in handle (a fade in
/// there dropped the transition; the engine refuses it now): the pointer there trims the edge.
#[test]
fn a_transitioned_in_corner_has_no_fade_handle() {
    let (mut h, a, b) = harness();
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 4})).unwrap();
    let id = clip_ids(&h, b)[0];
    // The clips have no handles: the transition moves the later clips, as before.
    h.state_mut().session.execute("clip.transition", json!({"layer": id, "length": 1.0, "ripple": true})).unwrap();
    h.run_steps(2);
    let cursor_at = |h: &mut Harness<'_, EffectcraftApp>, p: Pos2| {
        h.event(Event::PointerMoved(p));
        h.run_steps(3);
        h.output().platform_output.cursor_icon
    };
    let ra = clip_rect(&h, a, 0);
    assert_eq!(cursor_at(&mut h, pos2(ra.min.x + 2.0, ra.min.y + 3.0)), egui::CursorIcon::Crosshair, "a plain clip's fade handle");
    let rb = clip_rect(&h, b, 0);
    assert_eq!(cursor_at(&mut h, pos2(rb.min.x + 2.0, rb.min.y + 3.0)), egui::CursorIcon::ResizeHorizontal, "the edge, not a fade");
    let corner = pos2(rb.min.x + 2.0, rb.min.y + 3.0);
    let dx = x_of(&h, 0.5) - x_of(&h, 0.0);
    drag(&mut h, corner, corner + vec2(dx, 0.0), Modifiers::SHIFT);
    let l = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.id.0 == id).unwrap().clone();
    assert!(l.clip.unwrap().fade_in.is_none(), "no fade in");
    assert!(!h.state().ui.status.contains("remove the transition"), "{}", h.state().ui.status);
}

/// The corner triangles (fade handles) drawn with a corner at `at`, opening right.
fn in_handles_at(h: &Harness<'_, EffectcraftApp>, at: Pos2) -> usize {
    h.output()
        .shapes
        .iter()
        .filter(|c| match &c.shape {
            egui::Shape::Path(p) => p.closed && p.points.len() == 3 && p.points[0].distance(at) < 1.5 && (p.points[1].x - p.points[0].x - 7.0).abs() < 0.5,
            _ => false,
        })
        .count()
}

/// Nor is the fade-in triangle drawn there (it did nothing); the plain
/// clip's in corner and the transitioned clip's out corner keep theirs.
#[test]
fn a_transitioned_in_corner_draws_no_fade_handle() {
    let (mut h, a, b) = harness();
    h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 4})).unwrap();
    let id = clip_ids(&h, b)[0];
    // The clips have no handles: the transition moves the later clips, as before.
    h.state_mut().session.execute("clip.transition", json!({"layer": id, "length": 1.0, "ripple": true})).unwrap();
    h.run_steps(3);
    let (ra, rb) = (clip_rect(&h, a, 0), clip_rect(&h, b, 0));
    assert!(in_handles_at(&h, ra.min) >= 1, "a plain clip's fade-in triangle");
    assert_eq!(in_handles_at(&h, rb.min), 0, "no fade-in triangle under the transition");
    let out_handles = h
        .output()
        .shapes
        .iter()
        .filter(|c| matches!(&c.shape, egui::Shape::Path(p) if p.closed && p.points.len() == 3 && p.points[0].distance(pos2(rb.max.x, rb.min.y)) < 1.5))
        .count();
    assert!(out_handles >= 1, "the transitioned clip keeps its fade-out triangle");
}

// ---- the clip menu's Layer-menu rows

/// Like `harness`, with a red solid in A and a green one in B (so a blend shows in the frame).
fn menu_harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let (mut h, a, b) = harness();
    for (item, color) in [(a, "#ff0000"), (b, "#00ff00")] {
        let s = &mut h.state_mut().session;
        s.execute("comp.open", json!({"comp": item})).unwrap();
        s.execute("layer.newSolid", json!({"color": color, "width": 160, "height": 90})).unwrap();
    }
    let master = h.state().session.project.settings.master.unwrap().0;
    h.state_mut().session.execute("comp.open", json!({"comp": master})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    // Hollistic: tall enough for the whole clip menu with its clip actions (it scrolls in 1000 px).
    h.set_size(vec2(1600.0, 1300.0));
    h.run_steps(3);
    (h, a, b)
}

/// Right-click `at` and wait for the menu.
fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

/// A menu row by its text, or by its text followed by its shortcut hint (the row's
/// accessibility label is `Delete Delete`: the text, a space, the key, which has no space).
fn menu_row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    // Egui 0.37 draws a submenu's arrow apart from its label, so "New" may also
    // name another control: the menu, drawn last, has the last match.
    // And only a row of an open popup: the Inspector beside the timeline has rows of the
    // same names (Fade In, Smooth Motion…).
    egui_kittest::kittest::Queryable::query_all_by_label(h, label).rfind(in_popup).or_else(|| {
        egui_kittest::kittest::Queryable::query_all_by(h, move |n| {
            n.label().is_some_and(|l| l.strip_prefix(label).is_some_and(|rest| rest.starts_with(' ') && !rest.trim().contains(' ')))
        })
        .find(in_popup)
    })
}

/// Whether `n` is drawn in a popup or menu, not in a panel.
fn in_popup(n: &egui_kittest::Node<'_>) -> bool {
    use egui::accesskit::Role;
    let mut up = n.accesskit_node().parent();
    for _ in 0..64 {
        let Some(p) = up else { return false };
        if matches!(p.role(), Role::Menu | Role::MenuListPopup | Role::Dialog) {
            return true;
        }
        up = p.parent();
    }
    false
}

/// Click the menu rows `labels` in turn.
fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        menu_row(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn menu_has(h: &Harness<'_, EffectcraftApp>, label: &str) -> bool {
    menu_row(h, label).is_some()
}

fn layer_of(h: &Harness<'_, EffectcraftApp>, id: u64) -> effectcraft_engine::project::Layer {
    h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(id)).unwrap().clone()
}

/// The middle pixel of the active sequence at `t`.
fn centre_px(h: &Harness<'_, EffectcraftApp>, t: f64) -> [f32; 4] {
    let s = &h.state().session;
    let img = effectcraft_engine::render::render_frame(&s.project, s.active_comp_id().unwrap(), effectcraft_engine::time::Tick::from_seconds_f64(t), 1.0);
    img.data[(img.height / 2 * img.width + img.width / 2) as usize]
}

fn close_menu(h: &mut Harness<'_, EffectcraftApp>) {
    h.event(Event::Key { key: Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

/// Blending Mode in the clip menu acts on the selection's unlocked clips (the
/// locked one is left out), is one undo step, and shows in the frame in both views.
#[test]
fn the_clip_menu_blends_the_unlocked_clips_of_the_selection() {
    let (mut h, a, b) = menu_harness();
    let lb = add_b(&mut h, b, 1, 0.0);
    let la = h_layer(&h.state().session, a);
    h.state_mut().session.execute("tracks.set", json!({"index": 0, "locked": true})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [la, lb]})).unwrap();
    h.run_steps(2);
    let before = centre_px(&h, 1.0);
    assert!(before[1] > 0.9 && before[0] < 0.1, "green over red: {before:?}");
    let target = rect(&h, &format!("edit.clip.{lb}.video")).center();
    right_click(&mut h, target);
    menu_pick(&mut h, &["Blending Mode", "Multiply"]);
    assert_eq!(format!("{:?}", layer_of(&h, lb).blend_mode), "Multiply");
    assert_eq!(format!("{:?}", layer_of(&h, la).blend_mode), "Normal", "the locked clip is left out");
    let after = centre_px(&h, 1.0);
    assert!(after[1] < 0.1, "multiplied: {after:?}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(format!("{:?}", layer_of(&h, lb).blend_mode), "Normal");
    assert_eq!(centre_px(&h, 1.0), before);
}

/// The Edit view's clip menu shows Blending Mode, Duplicate, Delete and Reveal in
/// Project, and the toolbar's automation labels name their buttons.
#[test]
fn the_edit_view_clip_menu_and_toolbar_labels() {
    let _turn = crate::common::turn();
    let (mut h, a, _) = menu_harness();
    h.run_steps(3);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    assert!(menu_has(&h, "Blending Mode") && menu_has(&h, "Duplicate") && menu_has(&h, "Delete"));
    assert!(menu_has(&h, "Show in Media"));
    close_menu(&mut h);
    assert_eq!(h.state().auto.find("edit.toolbar.fit").map(|e| e.label.clone()), Some("Fit".to_string()));
}

/// Transform ▸ Flip Horizontal and Masks ▸ New Mask act on the clip, one undo step each.
#[test]
fn the_clip_menu_transforms_and_masks_the_clip() {
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    let n = h.state().session.history.undo.len();
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    menu_pick(&mut h, &["Transform", "Flip Horizontal"]);
    let sx = layer_of(&h, la).props.prop("transform/scale").unwrap().value_at(effectcraft_engine::time::Tick::ZERO).as_vec3()[0];
    assert!(sx < 0.0, "flipped: {sx}");
    assert_eq!(h.state().session.history.undo.len(), n + 1);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Masks", "New Mask"]);
    assert_eq!(h.state().session.history.undo.len(), n + 2);
    assert!(layer_of(&h, la).props.sub("masks").is_some_and(|m| !m.children.is_empty()), "one mask");
}

/// Smooth Motion ▸ AI (Hollistic: was Frame Blending ▸ AI Interpolation) sets the
/// switch and survives a trim.
#[test]
fn the_clip_menu_sets_frame_blending_and_it_survives_a_trim() {
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    // By the rows' automation ids: the clip panel's Smooth Motion box has the same words.
    let row = rect(&h, "edit.clipMenu.smoothMotion").center();
    click(&mut h, row);
    h.run_steps(2);
    let row = rect(&h, "edit.clipMenu.smoothMotion.ai").center();
    click(&mut h, row);
    assert_eq!(layer_of(&h, la).switches.frame_blend, effectcraft_engine::project::FrameBlend::Ai);
    h.state_mut().session.execute("layer.select", json!({"layers": [la]})).unwrap();
    h.state_mut().session.execute("clip.trim", json!({"layers": [la], "edge": "out", "delta": -1.0})).unwrap();
    assert_eq!(layer_of(&h, la).switches.frame_blend, effectcraft_engine::project::FrameBlend::Ai);
}

/// Hollistic (phase G): Clip Settings… is greyed out on a clip that has no settings (a nested
/// timeline here), where it used to do nothing; on a color clip it opens Color Clip Settings.
#[test]
fn clip_settings_is_greyed_out_on_a_clip_without_settings() {
    let (mut h, a, _) = menu_harness();
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    assert!(menu_row(&h, "Clip Settings…").unwrap().accesskit_node().is_disabled(), "a nested timeline has no settings");
    close_menu(&mut h);
    let solid = h.state_mut().session.execute("layer.newSolid", json!({"color": "#0000ff", "width": 320, "height": 180})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    let at = rect(&h, &format!("edit.clip.{solid}.video")).center();
    right_click(&mut h, at);
    let row = menu_row(&h, "Clip Settings…").unwrap();
    assert!(!row.accesskit_node().is_disabled(), "a color clip has settings");
    row.click();
    h.run_steps(3);
    assert_eq!(h.state().dialog, Some(effectcraft_ui_egui::Dialog::SolidSettings));
}

/// Hollistic: the clip actions block near the top of the clip menu (Split Scenes, Cut
/// Out ▸, Smooth Motion ▸, Upscale, Restore / Enhance quality, Remove Object…, Blur Faces),
/// with automation ids; an adjustment clip's menu has none of them.
#[test]
fn the_clip_menu_has_the_clip_actions_but_not_on_an_adjustment_clip() {
    const ROWS: [&str; 7] = ["Split Scenes", "Cut Out", "Smooth Motion", "Upscale", "Restore / Enhance Quality", "Remove Object…", "Blur Faces"];
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    for r in ROWS {
        assert!(menu_has(&h, r), "{r} is in the clip menu");
    }
    // Near the top: before Copy (Cut's name also starts Cut Out).
    let y = |l: &str| menu_row(&h, l).unwrap().rect().min.y;
    assert!(y("Split Scenes") < y("Copy") && y("Blur Faces") < y("Copy"), "the block is near the top");
    for id in ["splitScenes", "cutOut", "smoothMotion", "upscale", "restore", "removeObject", "blurFaces"] {
        assert!(h.state().auto.find(&format!("edit.clipMenu.{id}")).is_some(), "edit.clipMenu.{id} is registered");
    }
    // Without a mask Remove Object says what to do first.
    assert!(menu_row(&h, "Remove Object…").unwrap().accesskit_node().is_disabled());
    menu_pick(&mut h, &["Cut Out"]);
    use effectcraft_engine::commands::clip_actions::CUT_OUT;
    for r in CUT_OUT.iter().flat_map(|g| g.iter()).map(|r| r.label) {
        assert!(menu_has(&h, r), "Cut Out ▸ {r}");
    }
    menu_pick(&mut h, &["Black Background"]);
    assert_eq!(layer_of(&h, la).blend_mode, effectcraft_engine::color::BlendMode::Screen);
    // Upscale puts AI Upscale on the clip and opens Effect Controls.
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    menu_pick(&mut h, &["Upscale"]);
    let fx: Vec<String> = layer_of(&h, la).effects().map(|f| f.groups().map(|g| g.match_id.clone()).collect()).unwrap_or_default();
    assert_eq!(fx, ["ec.ai.upscale"]);
    // An adjustment clip: none of them.
    let adj = h.state_mut().session.execute("clip.addAdjustment", json!({"time": 10.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    let at = rect(&h, &format!("edit.clip.{adj}.video")).center();
    right_click(&mut h, at);
    assert!(menu_has(&h, "Cut"), "the menu is open");
    for r in ROWS {
        assert!(!menu_has(&h, r), "{r} is not in an adjustment clip's menu");
    }
}

/// Move to Track Above puts the clip on V2, drawn over V1's clips; V1 has no track below.
#[test]
fn the_clip_menu_moves_a_clip_to_the_track_above() {
    let (mut h, a, b) = menu_harness();
    let lb = add_b(&mut h, b, 0, 4.0);
    let la = h_layer(&h.state().session, a);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    menu_pick(&mut h, &["Move to Track Above"]);
    let c = h.state().session.active_comp().unwrap();
    assert_eq!(layer_of(&h, la).clip.unwrap().video, Some(1));
    assert_eq!(layer_of(&h, lb).clip.unwrap().video, Some(0));
    let pos = |id: u64| c.layers.iter().position(|l| l.id.0 == id).unwrap();
    assert!(pos(la) < pos(lb), "a higher track is earlier in the stack");
    let at = clip_rect(&h, b, 0).center();
    right_click(&mut h, at);
    let row = egui_kittest::kittest::Queryable::get_by_label(&h, "Move to Track Below");
    assert!(row.accesskit_node().is_disabled(), "V1 has no track below");
}

/// Hollistic: the clip menu's one "Add transition" puts a dissolve on the cut before a clip with
/// none after it (one undo step), and Remove Transition takes it off.
#[test]
fn the_clip_menu_adds_a_transition_on_a_cut() {
    let (mut h, _, b) = menu_harness();
    let lb = add_b(&mut h, b, 0, 4.0);
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    let n = h.state().session.history.undo.len();
    let at = clip_rect(&h, b, 0).center();
    right_click(&mut h, at);
    menu_pick(&mut h, &["Add transition"]);
    assert_eq!(h.state().session.history.undo.len(), n + 1, "one undo step");
    let tr = layer_of(&h, lb).clip.and_then(|m| m.transition_in).expect("a transition");
    assert_eq!(tr.kind, effectcraft_engine::project::edit_sequence::TransitionKind::Dissolve);
    h.run_steps(3);
    let at = clip_rect(&h, b, 0).center();
    right_click(&mut h, at);
    menu_pick(&mut h, &["Remove Transition"]);
    assert!(layer_of(&h, lb).clip.and_then(|m| m.transition_in).is_none(), "removed");
}

/// Right-clicks the transition on the in edge of layer `lb` (its overlap on the timeline).
fn right_click_transition(h: &mut Harness<'_, EffectcraftApp>, lb: u64) {
    h.run_steps(3);
    let at = rect(h, &format!("edit.transition.{lb}")).center();
    right_click(h, at);
}

/// A right-click on a transition ▸ Transition ▸ Wipe ▸ Right is one undo step, and
/// the transition names itself "Wipe →"; Dip to Colour ▸ White dips through white.
#[test]
fn the_transition_menu_makes_a_wipe_right() {
    let (mut h, _, b) = menu_harness();
    let lb = add_b(&mut h, b, 0, 4.0);
    // The clips have no handles: the transition moves B, as before.
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    h.state_mut().session.execute("clip.transition", json!({"layer": lb, "length": 0.5})).unwrap();
    let n = h.state().session.history.undo.len();
    right_click_transition(&mut h, lb);
    menu_pick(&mut h, &["Transition", "Wipe", "Right →"]);
    assert_eq!(h.state().session.history.undo.len(), n + 1, "one undo step");
    let tr = layer_of(&h, lb).clip.and_then(|m| m.transition_in).expect("a transition");
    assert_eq!(
        (tr.kind, tr.direction),
        (effectcraft_engine::project::edit_sequence::TransitionKind::Wipe, effectcraft_engine::project::edit_sequence::Direction::Right)
    );
    h.run_steps(3);
    let label = h.state().auto.find(&format!("edit.transition.{lb}")).map(|e| e.label.clone()).unwrap_or_default();
    assert!(label.starts_with("Wipe → · "), "{label}");
    right_click_transition(&mut h, lb);
    menu_pick(&mut h, &["Transition", "Dip to Colour", "White"]);
    let tr = layer_of(&h, lb).clip.and_then(|m| m.transition_in).expect("a transition");
    assert_eq!(tr.colour, Some([1.0; 3]));
    assert_eq!(h.state().session.history.undo.len(), n + 2);
}

/// The Fade In row is disabled on a clip with a transition (the engine refuses it).
#[test]
fn the_clip_menu_disables_fade_in_under_a_transition() {
    let (mut h, a, b) = menu_harness();
    let lb = add_b(&mut h, b, 0, 4.0);
    // The clips have no handles: the transition moves the later clips, as before.
    h.state_mut().session.execute("clip.transition", json!({"layer": lb, "length": 1.0, "ripple": true})).unwrap();
    h.run_steps(2);
    let at = clip_rect(&h, b, 0).center();
    right_click(&mut h, at);
    assert!(menu_row(&h, "Fade In").expect("Fade In").accesskit_node().is_disabled());
    assert!(!menu_row(&h, "Fade Out").expect("Fade Out").accesskit_node().is_disabled());
    close_menu(&mut h);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    assert!(!menu_row(&h, "Fade In").expect("Fade In").accesskit_node().is_disabled());
}

// ---- Hold Last Frame, New ▸ in lanes, header, transition and marker rows

fn undo_steps(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

/// Hold Last Frame in the clip menu fills the gap after the clip: one undo step, the
/// clip ends where the next one starts, and the row is there on a plain clip.
#[test]
fn the_clip_menu_holds_the_last_frame_through_the_gap() {
    let (mut h, a, b) = menu_harness();
    let lb = add_b(&mut h, b, 0, 5.0);
    let la = h_layer(&h.state().session, a);
    let n = undo_steps(&h);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    assert!(!egui_kittest::kittest::Queryable::get_by_label(&h, "Hold Last Frame").accesskit_node().is_disabled());
    menu_pick(&mut h, &["Hold Last Frame"]);
    let l = layer_of(&h, la);
    assert_eq!(l.out_point.seconds(), 5.0, "ends where B starts");
    assert!(l.props.get("timeRemap").is_some());
    assert_eq!(layer_of(&h, lb).in_point.seconds(), 5.0);
    assert_eq!(undo_steps(&h), n + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer_of(&h, la).out_point.seconds(), 4.0);
}

/// The row is disabled when the command would refuse: the next clip touches
/// this one and ripple is off (it was enabled and only failed when picked).
#[test]
fn the_hold_last_frame_row_is_disabled_without_room() {
    let (mut h, a, b) = menu_harness();
    let _lb = add_b(&mut h, b, 0, 4.0);
    let la = h_layer(&h.state().session, a);
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    assert!(egui_kittest::kittest::Queryable::get_by_label(&h, "Hold Last Frame").accesskit_node().is_disabled(), "no room after the clip");
    close_menu(&mut h);
    assert_eq!(layer_of(&h, la).out_point.seconds(), 4.0);
}

/// right-click on an empty V2 at 3 s ▸ New ▸ Solid makes a solid clip there (5 s
/// long); New ▸ Adjustment Layer makes an FX-lane clip; one undo step each.
#[test]
fn the_empty_lane_menu_makes_solid_and_adjustment_clips_at_the_pointer() {
    let (mut h, _, b) = menu_harness();
    // V2 holds a clip (at 20 s): on an empty track the Solid spans the clips.
    add_b(&mut h, b, 1, 20.0);
    let v2 = rect(&h, "edit.track.v.1");
    let n = undo_steps(&h);
    let before: Vec<u64> = h.state().session.active_comp().unwrap().layers.iter().map(|l| l.id.0).collect();
    let at = pos2(x_of(&h, 3.0), v2.center().y);
    right_click(&mut h, at);
    menu_pick(&mut h, &["New", "Color clip"]);
    let c = h.state().session.active_comp().unwrap();
    let made: Vec<_> = c.layers.iter().filter(|l| !before.contains(&l.id.0)).collect();
    assert_eq!(made.len(), 1);
    let (i, o) = (made[0].in_point.seconds(), made[0].out_point.seconds());
    assert!(near(i, 3.0) && near(o, 8.0), "{i}..{o}");
    assert_eq!(made[0].clip.as_ref().and_then(|m| m.video), Some(1), "on V2");
    assert!(matches!(made[0].source, effectcraft_engine::project::LayerSource::Solid { .. }));
    assert_eq!(undo_steps(&h), n + 1);
    // The adjustment layer, on V2 after the solid.
    let known: Vec<u64> = c.layers.iter().map(|l| l.id.0).collect();
    let at = pos2(x_of(&h, 12.0), v2.center().y);
    right_click(&mut h, at);
    menu_pick(&mut h, &["New", "Adjustment Layer"]);
    let c = h.state().session.active_comp().unwrap();
    let adj: Vec<_> = c.layers.iter().filter(|l| !known.contains(&l.id.0)).collect();
    assert_eq!(adj.len(), 1);
    assert!(adj[0].switches.adjustment && near(adj[0].in_point.seconds(), 12.0));
    // Adjustment clips — an adjustment clip on V2 (free there), not the FX lane.
    let lay = effectcraft_engine::project::edit_sequence::layout(&h.state().session.project, c);
    assert!(lay.bar(adj[0].id, effectcraft_engine::project::edit_sequence::BarKind::Video).is_some_and(|b| b.lane == 1), "on V2");
    assert_eq!(undo_steps(&h), n + 2);
    assert!(menu_has_after_open(&mut h, v2.center().y), "Sequence Settings… is in the menu");
}

fn menu_has_after_open(h: &mut Harness<'_, EffectcraftApp>, y: f32) -> bool {
    let at = pos2(x_of(h, 25.0), y);
    right_click(h, at);
    let r = menu_has(h, "Sequence Settings…") && menu_has(h, "New");
    close_menu(h);
    r
}

/// A track header's Lock Track row locks the track: moving its clip is refused.
#[test]
fn the_track_header_menu_locks_hides_and_mutes() {
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    let hdr = rect(&h, "edit.track.v.0");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(!menu_has(&h, "Solo Track") && menu_has(&h, "Hide Track"), "a video track has Hide, not Solo");
    menu_pick(&mut h, &["Lock Track"]);
    let c = h.state().session.active_comp().unwrap();
    assert!(c.edit.as_ref().unwrap().video_tracks[0].locked);
    let e = h.state_mut().session.execute("clip.move", json!({"layers": [la], "delta": 1.0})).unwrap_err();
    assert!(e.to_string().contains("locked") || e.to_string().contains("unlocked"), "{e}");
    // An audio track has Mute and Solo.
    let hdr = rect(&h, "edit.track.a.0");
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    menu_pick(&mut h, &["Solo Track"]);
    assert!(h.state().session.active_comp().unwrap().edit.as_ref().unwrap().audio_tracks[0].solo);
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(menu_has(&h, "Mute Track"));
}

/// A transition's menu ▸ Duration ▸ 1 s on a 0.5 s dissolve makes the overlap
/// 1 s; undo gives 0.5 s back; a curve change afterwards keeps the length.
#[test]
fn the_transition_menu_sets_the_duration() {
    let (mut h, a, b) = menu_harness();
    let lb = add_b(&mut h, b, 0, 4.0);
    let la = h_layer(&h.state().session, a);
    // The clips have no handles: the menu's transitions move B, as before.
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    h.state_mut().session.execute("clip.transition", json!({"layer": lb, "length": 0.5})).unwrap();
    h.run_steps(2);
    let overlap = |h: &Harness<'_, EffectcraftApp>| layer_of(h, la).out_point.seconds() - layer_of(h, lb).in_point.seconds();
    assert!(near(overlap(&h), 0.5));
    right_click_transition(&mut h, lb);
    menu_pick(&mut h, &["Transition", "Duration", "Cross Dissolve, 1 s"]); // The label says what it sets
    assert!(near(overlap(&h), 1.0), "{}", overlap(&h));
    let curve = effectcraft_engine::project::edit_sequence::FadeCurve::ALL.last().copied().unwrap();
    right_click_transition(&mut h, lb);
    menu_pick(&mut h, &["Transition", curve.label()]);
    assert!(near(overlap(&h), 1.0), "a curve change keeps it");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert!(near(overlap(&h), 0.5), "undo: {}", overlap(&h));
    // And in frames of the sequence (30 fps here): 12 f is 0.4 s.
    right_click_transition(&mut h, lb);
    menu_pick(&mut h, &["Transition", "Duration", "Cross Dissolve, 12 f"]);
    assert!(near(overlap(&h), 0.4), "{}", overlap(&h));
}

/// A ruler marker's menu converts it to a layer marker on the selected clip (same
/// comp time) and is disabled with nothing selected.
#[test]
fn the_ruler_marker_menu_converts_it_to_a_marker_on_the_selected_clip() {
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    h.state_mut().session.execute("comp.addMarker", json!({"time": 2.0})).unwrap();
    h.run_steps(2);
    let y = rect(&h, "edit.ruler").center().y;
    let at = pos2(x_of(&h, 2.0), y);
    right_click(&mut h, at);
    assert!(menu_has(&h, "Marker Settings..."), "renamed to match the Layer view");
    assert!(egui_kittest::kittest::Queryable::get_by_label(&h, "Convert to Clip Marker (selected clips)").accesskit_node().is_disabled(), "no clip selected");
    close_menu(&mut h);
    h.state_mut().session.execute("layer.select", json!({"layers": [la]})).unwrap();
    h.run_steps(2);
    let at = pos2(x_of(&h, 2.0), y);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Convert to Clip Marker (selected clips)"]);
    assert!(h.state().session.active_comp().unwrap().markers.is_empty());
    let l = layer_of(&h, la);
    assert_eq!(l.markers.len(), 1);
    assert_eq!(l.comp_time(l.markers[0].time).seconds(), 2.0);
}

/// D (Scroll to Current Time) and X (Scroll Topmost Selected Layer to Top) work in
/// the Edit view at once: the request waited for the Layer view to draw.
#[test]
fn d_and_x_scroll_the_edit_view() {
    let (mut h, _, b) = harness();
    h.state_mut().ui.focused = effectcraft_ui_egui::dock::PanelKind::Timeline;
    h.state_mut().ui.timeline.pps = Some(200.0);
    h.state_mut().ui.timeline.start = 10.0;
    set_time(&mut h, 11.0);
    assert_eq!(h.state().ui.timeline.start, 10.0, "on screen: not followed");
    key(&mut h, Key::D, Modifiers::NONE);
    let span = (rect(&h, "edit.ruler").width() - 6.0 - 10.0) as f64 / 200.0;
    let start = h.state().ui.timeline.start;
    assert!(h.state().ui.timeline.scroll_to.is_none(), "consumed");
    assert!((start + span / 2.0 - 11.0).abs() < 0.1, "centred: start {start} span {span}");
    // Enough tracks to scroll, a clip on one in the middle, selected: X brings its track to the top.
    for _ in 0..24 {
        h.state_mut().session.execute("tracks.add", json!({})).unwrap();
    }
    let id = add_b(&mut h, b, 12, 10.0);
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    let area = rect(&h, "edit.timeline.vscroll");
    assert!(h.state().auto.find(&format!("edit.clip.{id}.video")).is_none_or(|e| e.rect[1] > area.max.y), "below the view");
    key(&mut h, Key::X, Modifiers::NONE);
    let clip = rect(&h, &format!("edit.clip.{id}.video"));
    assert!(h.state().ui.timeline.scroll_to.is_none(), "consumed");
    assert!(clip.min.y >= area.min.y && clip.min.y < area.min.y + 12.0, "at the top: {clip:?} in {area:?}");
}

// ---- gesture fixes

fn press(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
}

/// Move the held pointer from `from` to `to` in `n` frames.
fn glide(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, n: usize) {
    for k in 1..=n {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / n as f32)));
        h.step();
    }
}

fn release(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn undo_len(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

/// A ripple trim snapped to the in point of the clip after it, which moves with the
/// edge: the edge stuck there and jumped a snapping distance at a time. Dragged a pixel at a time
/// (half a frame), it now moves by at most a frame per step.
#[test]
fn a_ripple_trim_follows_the_pointer_frame_by_frame() {
    let (mut h, a, b) = harness();
    add_b(&mut h, b, 0, 4.0);
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    h.state_mut().ui.timeline.pps = Some(60.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(3);
    // A's out edge, clear of B's in edge (B is on top there).
    let r = clip_rect(&h, a, 0);
    let from = pos2(r.max.x - 4.5, r.center().y + 6.0);
    press(&mut h, from);
    let start = from - vec2(10.0, 0.0);
    glide(&mut h, from, start, 5);
    let out = |h: &Harness<'_, EffectcraftApp>| spans(h, a)[0].1;
    let mut last = out(&h);
    assert!(last < 4.0, "the trim started: {last}");
    let mut worst: f64 = 0.0;
    for k in 1..=40 {
        h.event(Event::PointerMoved(start - vec2(k as f32, 0.0)));
        h.step();
        let o = out(&h);
        worst = worst.max((o - last).abs());
        last = o;
    }
    release(&mut h, start - vec2(40.0, 0.0));
    assert!(worst <= 1.0 / FPS + 1e-6, "a step moved the edge {worst} s");
    assert!(near(out(&h), 4.0 - 50.0 / 60.0), "under the pointer: {}", out(&h));
    assert!(near(spans(&h, b)[0].0, out(&h)), "B followed: {:?}", spans(&h, b));
}

/// Ctrl+Z in the middle of a move undoes it and ends the drag: the rest of the drag
/// doesn't move the clip again with a second undo step (it applied what it had applied before
/// the undo once more).
#[test]
fn ctrl_z_mid_drag_ends_the_drag() {
    let (mut h, a, _) = harness();
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    let dx = x_of(&h, 5.0) - x_of(&h, 0.0);
    press(&mut h, from);
    glide(&mut h, from, from + vec2(dx / 2.0, 0.0), 6);
    assert!(near(spans(&h, a)[0].0, 2.5), "{:?}", spans(&h, a));
    h.event(Event::Key { key: Key::Z, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::COMMAND });
    h.step();
    h.event(Event::Key { key: Key::Z, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::COMMAND });
    h.step();
    assert_eq!(spans(&h, a)[0].0, 0.0, "undone");
    glide(&mut h, from + vec2(dx / 2.0, 0.0), from + vec2(dx, 0.0), 6);
    release(&mut h, from + vec2(dx, 0.0));
    assert_eq!(spans(&h, a)[0].0, 0.0, "the drag made no further edit");
    assert_eq!(undo_len(&h), steps);
    assert_eq!(h.state().session.history.redo.len(), 1, "the move is one step, now undone");
}

/// A fade handle held still sends nothing (each frame ran `clip.fade` again, cloning
/// the project and running every sync).
#[test]
fn a_fade_drag_held_still_runs_no_command() {
    let (mut h, a, _) = harness();
    let r = clip_rect(&h, a, 0);
    let corner = pos2(r.min.x + 2.0, r.min.y + 3.0);
    let to = corner + vec2(x_of(&h, 1.0) - x_of(&h, 0.0), 0.0);
    let fades = |h: &Harness<'_, EffectcraftApp>| h.state().session.journal.iter().filter(|(c, _)| c == "clip.fade").count();
    press(&mut h, corner);
    h.event(Event::ModifiersChanged(Modifiers::SHIFT));
    glide(&mut h, corner, to, 6);
    let n = fades(&h);
    assert!(n >= 1);
    h.run_steps(30);
    assert_eq!(fades(&h), n, "nothing sent while the pointer stood still");
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::SHIFT });
    h.run_steps(3);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    let l = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).unwrap().clone();
    assert!(near(l.clip.unwrap().fade_in.expect("a fade in").len.seconds(), 1.0));
}

/// Escape cancels a move: the clip goes back and the undo history is as before the
/// drag; the rest of the drag does nothing.
#[test]
fn escape_cancels_a_move() {
    let (mut h, a, _) = harness();
    let steps = undo_len(&h);
    let top = h.state().session.history.undo.last().map(|(l, _)| l.clone());
    let from = clip_rect(&h, a, 0).center();
    let dx = x_of(&h, 3.0) - x_of(&h, 0.0);
    press(&mut h, from);
    glide(&mut h, from, from + vec2(dx, 0.0), 6);
    assert!(near(spans(&h, a)[0].0, 3.0), "{:?}", spans(&h, a));
    key(&mut h, Key::Escape, Modifiers::NONE);
    assert_eq!(spans(&h, a)[0].0, 0.0, "back where it was");
    assert_eq!(undo_len(&h), steps);
    assert_eq!(h.state().session.history.undo.last().map(|(l, _)| l.clone()), top);
    glide(&mut h, from + vec2(dx, 0.0), from + vec2(dx * 2.0, 0.0), 6);
    release(&mut h, from + vec2(dx * 2.0, 0.0));
    assert_eq!(spans(&h, a), vec![(0.0, 4.0)]);
    assert_eq!(undo_len(&h), steps);
}

/// Escape on a drag that changed nothing undoes nothing (the step before it stays).
#[test]
fn escape_on_a_drag_that_moved_nothing_undoes_nothing() {
    let (mut h, a, _) = harness();
    let id = clip_ids(&h, a)[0];
    h.state_mut().session.execute("clip.move", json!({"layers": [id], "delta": 1.0})).unwrap();
    h.run_steps(2);
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    press(&mut h, from);
    // Down within the track: the drag starts, nothing moves.
    glide(&mut h, from, from + vec2(0.0, 10.0), 5);
    key(&mut h, Key::Escape, Modifiers::NONE);
    release(&mut h, from + vec2(0.0, 10.0));
    assert_eq!(spans(&h, a), vec![(1.0, 5.0)], "the earlier move stays");
    assert_eq!(undo_len(&h), steps);
}

/// Each sequence keeps its own panel state: a gap selected or tracks scrolled in one
/// don't show in another.
#[test]
fn the_panel_state_belongs_to_its_sequence() {
    let (mut h, a, b) = harness();
    let master = h.state().session.active_comp_id().unwrap().0;
    let r = h.state_mut().session.execute("sequence.new", json!({"name": "Other", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let other = r["comp"].as_u64().unwrap_or_else(|| panic!("the new sequence's id: {r}"));
    for c in [master, other] {
        h.state_mut().session.execute("comp.open", json!({"comp": c})).unwrap();
        if c == other {
            h.state_mut().session.execute("clip.add", json!({"item": a, "lane": 0, "time": 0})).unwrap();
        }
        h.state_mut().session.execute("clip.add", json!({"item": b, "lane": 0, "time": 6})).unwrap();
        for _ in 0..24 {
            h.state_mut().session.execute("tracks.add", json!({})).unwrap();
        }
        h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    }
    h.state_mut().ui.focused = effectcraft_ui_egui::dock::PanelKind::Timeline;
    h.run_steps(3);
    // Other, as it opens: no gap selected, its top track's header where it is unscrolled.
    let top = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len() - 1;
    let header = format!("edit.track.v.{top}");
    let y0 = rect(&h, &header).min.y;
    assert!(h.state().auto.find("edit.gap").is_none());
    // Master: scroll V1 up to the top (X on its clip), then select the gap on V1.
    h.state_mut().session.execute("comp.open", json!({"comp": master})).unwrap();
    let id = clip_ids(&h, b)[0];
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    key(&mut h, Key::X, Modifiers::NONE);
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let v1 = rect(&h, "edit.track.v.0");
    let gap = pos2(x_of(&h, 5.0), v1.center().y);
    click(&mut h, gap);
    assert!(h.state().auto.find("edit.gap").is_some(), "the gap is selected in Master");
    assert!(h.state().auto.find(&header).is_none_or(|e| e.rect[1] < y0 - 1.0), "Master is scrolled");
    // Other again: neither shows there.
    h.state_mut().session.execute("comp.open", json!({"comp": other})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("edit.gap").is_none(), "Master's gap");
    assert_eq!(rect(&h, &header).min.y, y0, "Master's scroll");
    // Back in Master, its gap is still selected.
    h.state_mut().session.execute("comp.open", json!({"comp": master})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("edit.gap").is_some());
}

/// Reverse shuttle (J) past the left of the view pages back with the playhead near
/// the right (it re-centred, as for a playhead moved while stopped).
#[test]
fn reverse_shuttle_pages_left() {
    let (mut h, _, _) = harness();
    h.state_mut().ui.focused = effectcraft_ui_egui::dock::PanelKind::Timeline;
    h.state_mut().ui.timeline.pps = Some(200.0);
    h.state_mut().ui.timeline.start = 20.0;
    h.run_steps(2);
    set_time(&mut h, 20.3);
    assert_eq!(h.state().ui.timeline.start, 20.0);
    key(&mut h, Key::J, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), -1);
    for _ in 0..600 {
        h.step();
        if h.state().ui.timeline.start != 20.0 {
            break;
        }
    }
    let start = h.state().ui.timeline.start;
    let span = (rect(&h, "edit.ruler").width() - 6.0 - 10.0) as f64 / 200.0;
    let t = time(&h);
    key(&mut h, Key::K, Modifiers::NONE);
    assert!(start < 20.0, "the view followed: {start}");
    assert!(t - start > span * 0.75, "paged with the playhead near the right: t {t} start {start} span {span}");
}

/// A trim edge snapped to the playhead stays there while the pointer moves
/// within the snapping distance. Leaving out the candidate under the edge (for the clip that moves
/// with a ripple trim) also left out the playhead the edge had just snapped to, so the next frame
/// let the edge go to the pointer and the one after snapped it back: it flickered a frame either
/// way on every pointer move.
#[test]
fn a_trim_snapped_to_the_playhead_stays_there() {
    let (mut h, a, _) = harness();
    h.state_mut().ui.timeline.pps = Some(60.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(3);
    set_time(&mut h, 3.0);
    let r = clip_rect(&h, a, 0);
    let from = pos2(r.max.x - 4.5, r.center().y + 6.0);
    press(&mut h, from);
    // 5 px right of the playhead: inside the snapping distance (8 px), 2.5 frames away.
    let at = pos2(x_of(&h, 3.0) + 5.0 - 4.5, from.y);
    glide(&mut h, from, at, 8);
    let out = |h: &Harness<'_, EffectcraftApp>| spans(h, a)[0].1;
    let mut seen = vec![out(&h)];
    for k in 0..12 {
        let dx = [0.0, 1.0, -1.0, 2.0][k % 4];
        h.event(Event::PointerMoved(at + vec2(dx, 0.0)));
        h.step();
        seen.push(out(&h));
    }
    release(&mut h, at);
    assert!(seen.iter().all(|o| (o - 3.0).abs() < 1e-6), "the edge stays on the playhead: {seen:?}");
    assert!((out(&h) - 3.0).abs() < 1e-6, "{}", out(&h));
}

/// The clip a few frames after a ripple-trimmed edge moves with it, so it
/// isn't a snapping point either: within the snapping distance it pulled the edge onto itself, then
/// (having moved on with it) let it go back, a gap's width each way.
#[test]
fn a_ripple_trim_ignores_the_clip_just_after_it() {
    let (mut h, a, b) = harness();
    add_b(&mut h, b, 0, 4.1);
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    h.state_mut().ui.timeline.pps = Some(60.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(3);
    let r = clip_rect(&h, a, 0);
    let from = pos2(r.max.x - 4.5, r.center().y + 6.0);
    press(&mut h, from);
    let start = from - vec2(10.0, 0.0);
    glide(&mut h, from, start, 5);
    let out = |h: &Harness<'_, EffectcraftApp>| spans(h, a)[0].1;
    let mut seen = vec![out(&h)];
    for k in 1..=20 {
        h.event(Event::PointerMoved(start + vec2(k as f32, 0.0)));
        h.step();
        seen.push(out(&h));
    }
    release(&mut h, start + vec2(20.0, 0.0));
    let worst = seen.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0, f64::max);
    assert!(worst <= 1.0 / FPS + 1e-6, "a step moved the edge {worst} s: {seen:?}");
    assert!(near(spans(&h, b)[0].0 - out(&h), 0.1), "the gap stays: {:?} {:?}", spans(&h, a), spans(&h, b));
}

/// Shift+Escape during a drag (Shift held to drag without snapping) cancels
/// it too: the shortcuts ran first and Shift+Escape (Activate Most Recent Composition) opened the
/// precomp opened before, leaving the moved clip where the drag had put it.
#[test]
fn shift_escape_cancels_a_drag_instead_of_switching_compositions() {
    let (mut h, a, _) = harness();
    let master = h.state().session.active_comp_id().unwrap().0;
    // A was opened from the sequence before: Shift+Escape there goes back to it.
    h.state_mut().session.execute("comp.open", json!({"comp": a})).unwrap();
    h.state_mut().session.execute("comp.open", json!({"comp": master})).unwrap();
    h.run_steps(3);
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    let dx = x_of(&h, 3.0) - x_of(&h, 0.0);
    press(&mut h, from);
    h.event(Event::ModifiersChanged(Modifiers::SHIFT));
    glide(&mut h, from, from + vec2(dx, 0.0), 6);
    assert!(near(spans(&h, a)[0].0, 3.0), "{:?}", spans(&h, a));
    key(&mut h, Key::Escape, Modifiers::SHIFT);
    assert_eq!(h.state().session.active_comp_id().unwrap().0, master, "still in the sequence");
    assert_eq!(spans(&h, a)[0].0, 0.0, "back where it was");
    assert_eq!(undo_len(&h), steps);
    release(&mut h, from + vec2(dx, 0.0));
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.step();
    assert_eq!(spans(&h, a), vec![(0.0, 4.0)]);
}

// ---------------------------------------------------------------- drops, focus, headers, ruler

use effectcraft_ui_egui::dock::PanelKind;

/// A 10 s clip with sound, 64x36; `delay_ms` makes the probe slow (a big movie).
struct AvMovies {
    delay_ms: u64,
}
impl effectcraft_engine::Importer for AvMovies {
    fn probe(&self, path: &str) -> std::result::Result<effectcraft_engine::project::Footage, String> {
        std::thread::sleep(std::time::Duration::from_millis(self.delay_ms));
        // A `.glb` reads as a 3D model (it can't be a clip).
        let model = path.ends_with(".glb");
        Ok(effectcraft_engine::project::Footage {
            path: path.to_string(),
            kind: if model { effectcraft_engine::project::FootageKind::Model } else { effectcraft_engine::project::FootageKind::Video },
            width: 64,
            height: 36,
            frame_rate: effectcraft_engine::time::FrameRate::FPS_30,
            duration: effectcraft_engine::time::Tick::from_seconds_f64(10.0),
            has_video: true,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Footage frames that remember the source times they were asked for.
static ASKED: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());
struct Recorder;
impl effectcraft_engine::render::FootageSource for Recorder {
    fn frame(
        &self,
        _: effectcraft_engine::project::ItemId,
        _: &effectcraft_engine::project::Footage,
        t: effectcraft_engine::time::Tick,
    ) -> Option<std::sync::Arc<effectcraft_engine::render::Image>> {
        if let Ok(mut v) = ASKED.lock() {
            v.push(t.seconds());
        }
        Some(std::sync::Arc::new(effectcraft_engine::render::Image::new(64, 36)))
    }
}

/// A sequence (30 s) with one imported 10 s movie (video + sound) at 0 s; `(harness, item)`.
fn av_harness(delay_ms: u64, footage: Option<std::sync::Arc<dyn effectcraft_engine::render::FootageSource>>) -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session { importer: Some(std::sync::Arc::new(AvMovies { delay_ms })), ..Default::default() };
    if let Some(f) = footage {
        s.footage = f;
    }
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/av/a.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(2);
    // The file is not on disk: dismiss the missing-footage notice.
    h.state_mut().dialog = None;
    h.run_steps(2);
    (h, item)
}

fn layer_count(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.active_comp().unwrap().layers.len()
}

/// The sound of the movie clip, detached into its own linked clip; both layer ids (picture, sound).
fn detach_sound(h: &mut Harness<'_, EffectcraftApp>) -> (u64, u64) {
    let c = h.state().session.active_comp().unwrap();
    let pic = c.layers[0].id.0;
    // Hollistic (Detach Audio makes independent clips): `keepLink` keeps the two linked.
    h.state_mut().session.execute("clip.detachAudio", json!({"layers": [pic], "keepLink": true})).unwrap();
    let c = h.state().session.active_comp().unwrap();
    assert_eq!(c.layers.len(), 2, "picture and sound");
    let snd = c.layers.iter().find(|l| l.id.0 != pic).unwrap().id.0;
    h.run_steps(2);
    (pic, snd)
}

/// With the viewer focused (not only the Timeline), Delete removes the selected
/// clip with its linked sound; so does Edit > Clear from the menu bar; the Project panel keeps its
/// own Delete.
#[test]
fn delete_and_clear_remove_clips_and_their_sound_with_the_viewer_focused() {
    let (mut h, _) = av_harness(0, None);
    let (pic, _) = detach_sound(&mut h);
    h.state_mut().session.execute("layer.select", json!({"layers": [pic]})).unwrap();
    h.state_mut().ui.focused = PanelKind::Composition;
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(layer_count(&h), 0, "the picture and its sound went");

    // Edit > Clear (the menu bar's command) does the same.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(layer_count(&h), 2);
    h.state_mut().session.execute("layer.select", json!({"layers": [pic]})).unwrap();
    h.state_mut().ui.focused = PanelKind::Composition;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "edit.clear", json!({})).unwrap();
    assert_eq!(layer_count(&h), 0, "Clear removed both");

    // The Project panel's Delete is not the timeline's.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [pic]})).unwrap();
    h.state_mut().ui.focused = PanelKind::Project;
    h.run_steps(2);
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(layer_count(&h), 2, "Project focus leaves the clips alone");
}

/// A selected mask vertex keeps Delete's own meaning (the vertex goes, the clip stays).
#[test]
fn delete_with_a_mask_vertex_selected_removes_the_vertex_not_the_clip() {
    let (mut h, _) = av_harness(0, None);
    let pic = h.state().session.active_comp().unwrap().layers[0].id.0;
    let mask = h.state_mut().session.execute("layer.addMask", json!({"layer": pic, "shape": "rect"})).unwrap()["mask"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [pic]})).unwrap();
    h.state_mut().session.state.selected_vertices = vec![effectcraft_engine::VertexRef { layer: effectcraft_engine::project::LayerId(pic), mask, index: 0 }];
    h.state_mut().ui.focused = PanelKind::Composition;
    h.run_steps(2);
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(layer_count(&h), 1, "the clip stays");
    // upstream's journal keeps only the outer command, so the mask is looked at.
    let vertices = |h: &Harness<'_, EffectcraftApp>| {
        let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(pic)).unwrap().clone();
        match l.props.find_group(mask).and_then(|g| g.get("path")).map(|p| p.value.clone()) {
            Some(effectcraft_engine::keyframe::Value::Path(sp)) => sp.vertices.len(),
            _ => 0,
        }
    };
    assert_eq!(vertices(&h), 3, "the vertex delete ran");
    assert!(h.state().session.state.selected_vertices.is_empty());
}

/// S and M reroute only over the tracks or the picture, and not for a call that
/// carries parameters; P / R / T / A / E / F say where the properties are (the keyframe lane).
#[test]
fn s_and_m_need_the_timeline_or_viewer_and_no_parameters() {
    let (mut h, a, _) = harness();
    set_time(&mut h, 2.0);
    h.state_mut().ui.focused = PanelKind::EffectControls;
    key(&mut h, Key::S, Modifiers::NONE);
    key(&mut h, Key::M, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 1, "no split from Effect Controls");
    assert!(h.state().session.active_comp().unwrap().markers.is_empty(), "no marker from Effect Controls");
    // An agent asking for the Layer-view command gets it, not a split.
    let id = clip_ids(&h, a)[0];
    h.state_mut().ui.focused = PanelKind::Timeline;
    let ctx = h.ctx.clone();
    let _ = effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "timeline.reveal.scale", json!({"layers": [id]}));
    assert_eq!(spans(&h, a).len(), 1, "parameters: not the split");
    // Over the Timeline S still splits and M still marks.
    key(&mut h, Key::S, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 2);
    key(&mut h, Key::M, Modifiers::NONE);
    assert_eq!(h.state().session.active_comp().unwrap().markers.len(), 1);
    // And the viewer works like the Timeline.
    h.state_mut().ui.focused = PanelKind::Composition;
    set_time(&mut h, 3.0);
    key(&mut h, Key::S, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 3);
    // The property keys explain themselves. they open the keyframe lane now; with no
    // Position keys there, the status bar says so.
    h.state_mut().ui.status.clear();
    key(&mut h, Key::P, Modifiers::NONE);
    assert!(h.state().ui.status.contains("keyframes"), "{}", h.state().ui.status);
}

/// Edit > Duplicate works with the viewer focused too.
#[test]
fn duplicate_works_with_the_viewer_focused() {
    let (mut h, a, _) = harness();
    let id = clip_ids(&h, a)[0];
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.state_mut().ui.focused = PanelKind::Composition;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "edit.duplicate", json!({})).unwrap();
    assert_eq!(clip_ids(&h, a).len(), 2, "a second copy of the clip");
    let c = h.state().session.active_comp().unwrap();
    assert!(c.layers.iter().all(|l| l.clip.is_some()), "both are clips, not Layer-view layers");
}

/// A drop below the last track makes the next one; one in the divider lands on the
/// nearer track.
#[test]
fn drops_below_the_last_track_and_in_the_divider_land_on_a_track() {
    let (mut h, item) = av_harness(0, None);
    // Not the clip placed already: a second copy dropped.
    let first = h.state().session.active_comp().unwrap().layers[0].id;
    let find = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layers.iter().find(|l| l.id != first).cloned();
    let from = rect(&h, &format!("project.item.{item}.name")).center();
    let a0 = rect(&h, "edit.track.a.0");
    let to = pos2(x_of(&h, 14.0), a0.max.y + 40.0);
    drag(&mut h, from, to, Modifiers::NONE);
    let l = find(&h).expect("the drop landed");
    assert_eq!(l.clip.clone().unwrap().audio, Some(1), "on a new audio track after A1: {:?}", l.clip);
    // The divider, nearer the pictures.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert!(find(&h).is_none());
    let v0 = rect(&h, "edit.track.v.0");
    let to = pos2(x_of(&h, 14.0), v0.max.y + 1.5);
    drag(&mut h, from, to, Modifiers::NONE);
    let l = find(&h).expect("the divider drop landed");
    assert_eq!(l.clip.clone().unwrap().video, Some(0), "on V1: {:?}", l.clip);
}

/// The cursor follows the gesture: the grab cursor over a clip's body, the grabbing one
/// while moving it, the resize cursor during a trim.
#[test]
fn the_cursor_follows_the_gesture() {
    let (mut h, a, _) = harness();
    let cursor = |h: &Harness<'_, EffectcraftApp>| h.output().platform_output.cursor_icon;
    let r = clip_rect(&h, a, 0);
    h.event(Event::PointerMoved(r.center()));
    h.run_steps(3);
    assert_eq!(cursor(&h), egui::CursorIcon::Grab, "over the body");
    press(&mut h, r.center());
    glide(&mut h, r.center(), r.center() + vec2(30.0, 0.0), 6);
    assert_eq!(cursor(&h), egui::CursorIcon::Grabbing, "while moving");
    release(&mut h, r.center() + vec2(30.0, 0.0));
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    // Trim: the resize cursor stays while the button is down.
    let r = clip_rect(&h, a, 0);
    let edge = pos2(r.max.x - 2.0, r.center().y + 6.0);
    press(&mut h, edge);
    glide(&mut h, edge, edge - vec2(40.0, 0.0), 6);
    assert_eq!(cursor(&h), egui::CursorIcon::ResizeHorizontal, "during a trim");
    release(&mut h, edge - vec2(40.0, 0.0));
}

/// Files dropped from the Media Browser import in the background: the drop returns at
/// once and the clip appears once the import is done.
#[test]
fn a_dropped_file_imports_in_the_background_and_then_becomes_a_clip() {
    let (mut h, _) = av_harness(400, None);
    let before = layer_count(&h);
    let v2 = rect(&h, "edit.track.v.1");
    let at = pos2(x_of(&h, 12.0), v2.center().y);
    egui::DragAndDrop::set_payload(&h.ctx, effectcraft_ui_egui::panels::DragPayload::Files(vec!["/slow/big.mp4".into()]));
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    let t0 = std::time::Instant::now();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.step();
    assert!(t0.elapsed() < std::time::Duration::from_millis(300), "the drop waited for the import: {:?}", t0.elapsed());
    assert_eq!(layer_count(&h), before, "not yet");
    assert!(h.state().ui.status.starts_with("Importing"), "{}", h.state().ui.status);
    for _ in 0..200 {
        if layer_count(&h) > before {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    assert_eq!(layer_count(&h), before + 1, "the clip arrived");
    let c = h.state().session.active_comp().unwrap();
    let l = c.layers.iter().find(|l| l.name == "big.mp4").expect("named after the file");
    assert!(near(l.in_point.seconds(), 12.0), "{}", l.in_point.seconds());
    assert_eq!(l.clip.as_ref().unwrap().video, Some(1), "on V2");
    // The "Importing…" status goes with the import (it hid the "Imported 1 item"
    // toast, and a failure's, for its 5 s).
    assert!(!h.state().ui.status.starts_with("Importing"), "stale status: {}", h.state().ui.status);
}

/// The audio track's volume field sits inside its row at Normal height.
#[test]
fn the_audio_track_volume_field_stays_inside_its_row() {
    let (h, _, _) = harness();
    let row = rect(&h, "edit.track.a.0");
    let gain = rect(&h, "edit.track.a.0.gain");
    assert!(gain.min.y >= row.min.y && gain.max.y <= row.max.y - 1.0, "{gain:?} in {row:?}");
}

/// The half-scrolled track header above the lane area does not answer clicks there.
#[test]
fn scrolled_track_headers_do_not_click_outside_the_lanes() {
    let (mut h, _, _) = harness();
    for _ in 0..24 {
        h.state_mut().session.execute("tracks.add", json!({})).unwrap();
    }
    h.run_steps(3);
    let area = rect(&h, "edit.timeline.area");
    let wheel = |h: &mut Harness<'_, EffectcraftApp>, dy: f32| {
        h.event(Event::PointerMoved(pos2(area.center().x, area.center().y)));
        h.event(Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, -dy),
            phase: egui::TouchPhase::Move,
            modifiers: Modifiers::NONE,
            source: egui::MouseWheelSource::Wheel,
        });
        h.run_steps(4);
    };
    // Scroll until a header's buttons sit above the lanes while the header still shows.
    let mut hit = None;
    for _ in 0..30 {
        wheel(&mut h, 9.0);
        for lane in 0..26 {
            let (Some(row), Some(btn)) =
                (h.state().auto.find(&format!("edit.track.v.{lane}")).cloned(), h.state().auto.find(&format!("edit.track.v.{lane}.off")).cloned())
            else {
                continue;
            };
            let (row_y1, btn_c) = (row.rect[1] + row.rect[3], btn.rect[1] + btn.rect[3] / 2.0);
            if row.rect[1] < area.min.y - 20.0 && row_y1 > area.min.y + 2.0 && btn_c < area.min.y - 2.0 {
                hit = Some((lane, pos2(btn.rect[0] + btn.rect[2] / 2.0, btn_c)));
            }
        }
        if hit.is_some() {
            break;
        }
    }
    let (lane, at) = hit.expect("a header half scrolled out of the lane area");
    let off = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks[lane].off;
    let was = off(&h);
    click(&mut h, at);
    assert_eq!(off(&h), was, "a click above the lanes toggled the hidden track's eye");
}

/// Step the app until no filmstrip request has arrived for `QUIET` steps in a row,
/// with no filmstrip decode still running (the frames are asked for on threads, so a fixed wait
/// raced them; a decode thread that hadn't reached the footage yet looked quiet too: 3010
/// review), at most `LIMIT`. With `want_new`, at least one request must have come in since the
/// call began.
fn settle_filmstrip_requests(h: &mut Harness<'static, EffectcraftApp>, want_new: bool) {
    const QUIET: usize = 10;
    const LIMIT: std::time::Duration = std::time::Duration::from_secs(5);
    let seen = |h: &Harness<'static, EffectcraftApp>| {
        (ASKED.lock().map(|v| v.len()).unwrap_or_default(), effectcraft_ui_egui::panels::edit_thumbs::stats(&h.ctx).requested)
    };
    let (began, first, mut quiet) = (std::time::Instant::now(), seen(h), 0);
    let mut last = first;
    while quiet < QUIET || (want_new && last == first) {
        assert!(began.elapsed() < LIMIT, "the filmstrip requests never settled (last {last:?}, quiet for {quiet} steps)");
        h.run_steps(1);
        std::thread::sleep(std::time::Duration::from_millis(10));
        let now = seen(h);
        if now == last && effectcraft_ui_egui::panels::edit_thumbs::stats(&h.ctx).pending == 0 {
            quiet += 1;
        } else {
            (last, quiet) = (now, 0);
        }
    }
}

/// A filmstrip follows Time Remap: a frozen clip's strip asks for one source frame.
#[test]
fn filmstrips_follow_time_remap() {
    let (mut h, _) = av_harness(0, Some(std::sync::Arc::new(Recorder)));
    let id = h.state().session.active_comp().unwrap().layers[0].id.0;
    // Let the frames asked for before the freeze land.
    settle_filmstrip_requests(&mut h, false);
    h.state_mut().session.execute("time.set", json!({"time": 3.0})).unwrap();
    h.state_mut().session.execute("layer.freezeFrame", json!({"layers": [id]})).unwrap();
    if let Ok(mut v) = ASKED.lock() {
        v.clear();
    }
    settle_filmstrip_requests(&mut h, true);
    let asked = ASKED.lock().map(|v| v.clone()).unwrap_or_default();
    // (The Project panel's own thumbnail of the movie asks for its first frame.)
    assert!(asked.iter().any(|t| (t - 3.0).abs() < 0.6), "the strip asked for the frozen frame: {asked:?}");
    assert!(asked.iter().all(|t| *t == 0.0 || (t - 3.0).abs() < 0.6), "a frozen clip shows its frozen frame, not {asked:?}");
}

/// The text drawn inside `area` (the labels of the ruler).
fn texts_in(h: &Harness<'_, EffectcraftApp>, area: Rect) -> Vec<String> {
    h.output()
        .shapes
        .iter()
        .filter_map(|c| match &c.shape {
            egui::Shape::Text(t) if area.contains(t.pos) => Some(t.galley.text().to_string()),
            _ => None,
        })
        .collect()
}

/// The ruler's labels are the project's time display: Start Timecode included, frame
/// numbers in the Frames style.
#[test]
fn the_ruler_labels_follow_the_time_display() {
    let (mut h, _, _) = harness();
    let ruler = rect(&h, "edit.ruler");
    let labels = texts_in(&h, ruler);
    assert!(labels.iter().any(|l| l == "0:00:00:00"), "{labels:?}");
    // A start timecode of one hour shifts every label.
    h.state_mut().session.execute("comp.settings", json!({"startTimecode": "1:00:00:00"})).unwrap();
    h.run_steps(3);
    let labels = texts_in(&h, ruler);
    assert!(labels.iter().any(|l| l.starts_with("1:00:")), "Start Timecode shows: {labels:?}");
    // Frames style: plain frame numbers.
    h.state_mut().session.execute("file.projectSettings", json!({"timeDisplay": "frames"})).unwrap();
    h.run_steps(3);
    let labels = texts_in(&h, ruler);
    assert!(labels.iter().any(|l| l == "00000"), "{labels:?}");
    assert!(labels.iter().all(|l| l.len() == 5 && l.chars().all(|c| c.is_ascii_digit())), "{labels:?}");
}

// ---------------------------------------------------------------- the viewer as program monitor

/// Comp pixel of the 320x180 test sequence -> screen point in the viewer.
fn viewer_pt(h: &Harness<'_, EffectcraftApp>, p: [f32; 2]) -> Pos2 {
    let c = rect(h, "viewer.comp");
    pos2(c.min.x + p[0] * c.width() / 320.0, c.min.y + p[1] * c.height() / 180.0)
}

fn selected(h: &Harness<'_, EffectcraftApp>) -> Vec<u64> {
    h.state().session.state.selected_layers.iter().map(|l| l.0).collect()
}

/// In Edit view the viewer's right-click shows the clip menu of the clip you see
/// (the same rows as a right-click on its bar, plus Copy Frame to Clipboard); the Layer view of
/// the same sequence keeps the Layer menu (Pre-compose...).
#[test]
fn the_viewer_right_click_shows_the_clip_menu_in_edit_view() {
    let (mut h, a, _) = menu_harness();
    const ROWS: [&str; 6] = ["Split at Playhead", "Delete", "Ripple Delete", "Duplicate", "Replace with Selected Project Item", "Blending Mode"];
    let at = clip_rect(&h, a, 0).center();
    right_click(&mut h, at);
    let on_bar: Vec<bool> = ROWS.iter().map(|r| menu_has(&h, r)).collect();
    assert!(on_bar.iter().all(|b| *b), "the bar's menu: {on_bar:?}");
    close_menu(&mut h);
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let at = viewer_pt(&h, [160.0, 90.0]);
    right_click(&mut h, at);
    for r in ROWS {
        assert!(menu_has(&h, r), "{r} is in the viewer's menu");
    }
    assert!(menu_has(&h, "Copy Frame to Clipboard"), "upstream's row stays");
    assert!(!menu_has(&h, "Group into One Clip…"), "not the Layer menu");
    assert_eq!(selected(&h), vec![h_layer(&h.state().session, a)], "the right-click picked the clip");
    close_menu(&mut h);
    // The Layer view of the same sequence keeps the Layer menu.
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap(); // A plain comp (the Layer view before)
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    let at = viewer_pt(&h, [160.0, 90.0]);
    right_click(&mut h, at);
    assert!(menu_has(&h, "Group into One Clip…"), "the Layer menu in Layer view");
}

/// Delete in the viewer's clip menu removes the picture and its linked sound
/// (`clip.delete`), and a plain click on the picture selects both.
#[test]
fn the_viewer_menu_deletes_a_clip_with_its_linked_sound() {
    let (mut h, _) = av_harness(0, None);
    let (pic, snd) = detach_sound(&mut h);
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let at = viewer_pt(&h, [160.0, 90.0]);
    click(&mut h, at);
    let sel = selected(&h);
    assert!(sel.contains(&pic) && sel.contains(&snd) && sel.len() == 2, "the picture and its sound: {sel:?}");
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let at = viewer_pt(&h, [160.0, 90.0]);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Delete"]);
    assert_eq!(layer_count(&h), 0, "both went");
    assert!(h.state().session.journal.iter().any(|(c, _)| c == "clip.delete"), "through the clip command");
}

/// Ctrl+Shift+D (Split Layer) with the viewer focused splits clips like S: the right
/// piece keeps no fade in, the detached sound is cut too, one undo step.
#[test]
fn ctrl_shift_d_splits_clips_like_s() {
    let (mut h, _) = av_harness(0, None);
    let (pic, snd) = detach_sound(&mut h);
    h.state_mut().session.execute("clip.fade", json!({"layers": [pic], "edge": "in", "length": 1.0})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [pic]})).unwrap();
    set_time(&mut h, 5.0);
    h.state_mut().ui.focused = PanelKind::Composition;
    let steps = undo_steps(&h);
    key(&mut h, Key::D, Modifiers::COMMAND | Modifiers::SHIFT);
    assert_eq!(layer_count(&h), 4, "the picture and the sound were both cut");
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
    let c = h.state().session.active_comp().unwrap();
    let right: Vec<_> = c.layers.iter().filter(|l| near(l.in_point.seconds(), 5.0)).collect();
    assert_eq!(right.len(), 2, "a right piece of each");
    for l in &right {
        assert!(l.clip.as_ref().is_some_and(|m| m.fade_in.is_none()), "no fade in on the right piece of {}", l.id.0);
    }
    let left = c.layer(effectcraft_engine::project::LayerId(pic)).unwrap();
    assert!(left.clip.as_ref().is_some_and(|m| m.fade_in.is_some()), "the left piece keeps its fade in");
    assert!(
        c.layer(effectcraft_engine::project::LayerId(snd)).is_some_and(|l| near(l.out_point.seconds(), 5.0)),
        "the sound's left piece ends at the playhead"
    );
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(layer_count(&h), 2, "one undo puts both back");
}

/// An adjustment layer above a clip doesn't take the click: the clip you see is
/// picked; where only the adjustment layer is, it is; a selected adjustment layer doesn't shadow the
/// clip either.
#[test]
fn a_click_picks_the_clip_you_see_not_the_adjustment_layer_above_it() {
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    // Back to 100 % (Scale Clips to Sequence fits the 160×90 clip to the frame), so
    // the frame has a place where only the adjustment layer is.
    h.state_mut().session.execute("prop.set", json!({"layer": la, "path": "transform/scale", "value": [100.0, 100.0, 100.0]})).unwrap();
    let adj = h.state_mut().session.execute("clip.addLayer", json!({"kind": "adjustment", "time": 0.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    let at = viewer_pt(&h, [160.0, 90.0]);
    click(&mut h, at);
    assert_eq!(selected(&h), vec![la], "the clip, not the adjustment layer");
    let at = viewer_pt(&h, [20.0, 20.0]);
    click(&mut h, at);
    assert_eq!(selected(&h), vec![adj], "where only the adjustment layer is");
    let at = viewer_pt(&h, [160.0, 90.0]);
    click(&mut h, at);
    assert_eq!(selected(&h), vec![la], "a selected adjustment layer doesn't shadow the clip");
}

/// Captions are picked inside their text only, the marquee skips them, and
/// `caption_at` answers for the same point.
#[test]
fn captions_are_picked_by_their_text_and_skipped_by_the_marquee() {
    let (mut h, item) = av_harness(0, None);
    let words = [("Welcome", 0.2, 0.6), ("to", 0.65, 0.75), ("the", 0.8, 0.9), ("show.", 0.95, 1.4)];
    let words: Vec<serde_json::Value> = words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    h.state_mut().session.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 12]]})).unwrap();
    h.state_mut().session.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    set_time(&mut h, 1.0);
    let pic = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.caption.is_none()).unwrap().id.0;
    // Where the caption's text is: found through `caption_at` itself over a grid of comp points.
    let (cap, text_pts, clip_pts) = {
        let s = &h.state().session;
        let comp = s.active_comp().unwrap();
        let t = s.time();
        let cap = comp.layers.iter().find(|l| l.caption.is_some() && l.is_active_at(t)).expect("a caption page at 1 s").id;
        let ectx = effectcraft_engine::render::EvalCtx::new(&s.project, s.active_comp_id().unwrap(), comp, t);
        let (mut text, mut clip) = (vec![], vec![]);
        for y in (0..180).step_by(3) {
            for x in (0..320).step_by(3) {
                let found = effectcraft_ui_egui::panels::edit_viewer::caption_at(h.state(), &ectx, [x as f64, y as f64]);
                // The movie is 64x36 at the centre of the 320x180 picture.
                let on_movie = (128..192).contains(&x) && (72..108).contains(&y);
                match found {
                    Some(id) => {
                        assert_eq!(id, cap, "the only caption page at 1 s");
                        if !on_movie {
                            text.push([x as f32, y as f32]);
                        }
                    }
                    None if on_movie => clip.push([x as f32, y as f32]),
                    None => {}
                }
            }
        }
        (cap.0, text, clip)
    };
    assert!(!text_pts.is_empty(), "the caption has a text box off the movie");
    assert!(!clip_pts.is_empty(), "the movie has points outside the caption's text");
    let at = viewer_pt(&h, text_pts[text_pts.len() / 2]);
    click(&mut h, at);
    assert_eq!(selected(&h), vec![cap], "a click on the text selects the caption");
    let at = viewer_pt(&h, clip_pts[0]);
    click(&mut h, at);
    assert_eq!(selected(&h), vec![pic], "a click on the movie outside the text selects the movie");
    // A marquee over the whole picture takes the movie and no caption.
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    let (p0, p1) = (viewer_pt(&h, [2.0, 2.0]), viewer_pt(&h, [318.0, 178.0]));
    drag(&mut h, p0, p1, Modifiers::NONE);
    assert_eq!(selected(&h), vec![pic], "no caption in the marquee");
}

/// Two selected Project items dropped on the viewer become two clips end to end at the
/// playhead, in the Project's order, as one undo step.
#[test]
fn dropping_two_selected_project_items_on_the_viewer_adds_consecutive_clips() {
    let (mut h, a, b) = harness();
    set_time(&mut h, 6.0);
    h.state_mut().session.state.project_selection = vec![effectcraft_engine::project::ItemId(a), effectcraft_engine::project::ItemId(b)];
    h.run_steps(2);
    let steps = undo_steps(&h);
    let from = rect(&h, &format!("project.item.{a}.name")).center();
    let to = viewer_pt(&h, [160.0, 90.0]);
    drag(&mut h, from, to, Modifiers::NONE);
    let sa = spans(&h, a);
    assert!(sa.len() == 2 && near(sa[1].0, 6.0) && near(sa[1].1, 10.0), "A at the playhead: {sa:?}");
    let sb = spans(&h, b);
    assert!(sb.len() == 1 && near(sb[0].0, 10.0) && near(sb[0].1, 14.0), "B right after it: {sb:?}");
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(spans(&h, a).len(), 1);
    assert!(spans(&h, b).is_empty());
}

/// A footage item with saved In / Out marks 2-4 s dropped on the viewer, ripple on, makes
/// a clip of the marked range at the playhead on V1 and pushes the later clips; Alt overwrites.
#[test]
fn a_footage_item_with_marks_dropped_on_the_viewer_is_inserted_at_the_playhead() {
    let (mut h, item) = av_harness(0, None);
    h.state_mut().session.execute("footage.setIn", json!({"item": item, "frame": 60})).unwrap();
    h.state_mut().session.execute("footage.setOut", json!({"item": item, "frame": 119})).unwrap();
    h.state_mut().session.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    set_time(&mut h, 3.0);
    let end = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layers.iter().map(|l| l.out_point.seconds()).fold(0.0, f64::max);
    let new_clip = |h: &Harness<'_, EffectcraftApp>| {
        h.state()
            .session
            .active_comp()
            .unwrap()
            .layers
            .iter()
            .filter(|l| near(l.in_point.seconds(), 3.0) && near(l.out_point.seconds(), 5.0))
            .cloned()
            .collect::<Vec<_>>()
    };
    let from = rect(&h, &format!("project.item.{item}.name")).center();
    let to = viewer_pt(&h, [160.0, 90.0]);
    drag(&mut h, from, to, Modifiers::NONE);
    let made = new_clip(&h);
    assert_eq!(made.len(), 1, "one clip of the marked 2 s at the playhead");
    assert_eq!(made[0].clip.as_ref().and_then(|m| m.video), Some(0), "on V1");
    assert!(near(made[0].start_time.seconds(), 1.0), "it plays source 2-4 s: starts 1 s before its in point, {}", made[0].start_time.seconds());
    assert!(near(end(&h), 12.0), "the clip it cut was pushed 2 s: {}", end(&h));
    // Alt flips to overwrite: nothing moves.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert!(new_clip(&h).is_empty());
    let to = viewer_pt(&h, [160.0, 90.0]);
    drag(&mut h, from, to, Modifiers::ALT);
    assert_eq!(new_clip(&h).len(), 1);
    assert!(near(end(&h), 10.0), "overwritten, nothing pushed: {}", end(&h));
}

/// An effect dropped on the picture goes on the clip you see, not the adjustment
/// layer above it.
#[test]
fn an_effect_dropped_on_the_viewer_lands_on_the_clip_under_an_adjustment_layer() {
    let (mut h, a, _) = menu_harness();
    let la = h_layer(&h.state().session, a);
    let adj = h.state_mut().session.execute("clip.addLayer", json!({"kind": "adjustment", "time": 0.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    let at = viewer_pt(&h, [160.0, 90.0]);
    egui::DragAndDrop::set_payload(&h.ctx, effectcraft_ui_egui::panels::DragPayload::Effect("ec.blur.gaussian".into()));
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let c = h.state().session.active_comp().unwrap();
    let has_fx = |id: u64| c.layer(effectcraft_engine::project::LayerId(id)).unwrap().effects().is_some_and(|fx| fx.groups().next().is_some());
    assert!(has_fx(la), "the clip has the effect");
    assert!(!has_fx(adj), "the adjustment layer doesn't");
}

/// Export queues the whole sequence, not the work area Mark Clip left on the
/// second clip; the timeline stays in view (the Render Queue is not raised); Cancel adds nothing.
#[test]
fn export_queues_the_whole_sequence_and_cancel_adds_nothing() {
    use effectcraft_engine::project::edit_sequence::content_end;
    use effectcraft_engine::project::render_queue::TimeSpan;
    let (mut h, _, b) = harness();
    let s = &mut h.state_mut().session;
    let second = s.execute("clip.add", json!({"item": b, "lane": 0, "time": 10})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [second]})).unwrap();
    s.execute("clip.markClip", json!({})).unwrap();
    let wa = s.active_comp().unwrap().work_area;
    assert!(near(wa.0.seconds(), 10.0) && near(wa.1.seconds(), 14.0), "Mark Clip left the work area on the second clip: {wa:?}");
    h.run_steps(3);
    // The dialog opens first; Cancel closes it and queues nothing.
    let at = rect(&h, "edit.toolbar.export").center();
    click(&mut h, at);
    assert!(h.state().auto.find("edit.export.ok").is_some(), "the Export dialog opened");
    assert!(h.state().session.project.render_queue.is_empty(), "opening it queues nothing");
    let at = settled(&mut h, "edit.export.cancel").center();
    click(&mut h, at);
    // `find` also reads the frame before: step past the one that still drew the dialog.
    h.run_steps(2);
    assert!(h.state().auto.find("edit.export.ok").is_none(), "Cancel closed the dialog");
    assert!(h.state().session.project.render_queue.is_empty(), "Cancel adds nothing");
    // Export: the whole sequence, 0 to the end of its last clip.
    let at = rect(&h, "edit.toolbar.export").center();
    click(&mut h, at);
    let at = settled(&mut h, "edit.export.ok").center();
    click(&mut h, at);
    let s = &h.state().session;
    assert_eq!(s.project.render_queue.len(), 1);
    let item = &s.project.render_queue[0];
    assert_eq!(item.settings.time_span, TimeSpan::LengthOfComp);
    let comp = s.active_comp().unwrap();
    assert_eq!(item.settings.span(comp), (effectcraft_engine::time::Tick::ZERO, content_end(comp).unwrap()), "0 to the last clip's end, not the marked clip");
    assert!(near(content_end(comp).unwrap().seconds(), 14.0));
    // The Timeline is still the front tab: Export didn't raise the Render Queue.
    assert!(h.state().ui.dock.is_visible(effectcraft_ui_egui::dock::PanelKind::Timeline));
    assert!(h.state().auto.find("edit.toolbar.export").is_some(), "the timeline stays in view");
}

/// The Export window's summary follows the Range choice.
#[test]
fn the_export_summary_follows_the_range_choice() {
    let (mut h, _, _) = harness();
    h.state_mut().session.execute("comp.workArea", json!({"start": 0.0, "end": 1.0})).unwrap();
    let at = rect(&h, "edit.toolbar.export").center();
    click(&mut h, at);
    settled(&mut h, "edit.export.ok");
    let summary = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find("edit.export.summary").map(|e| e.label.clone()).unwrap_or_default();
    let whole = summary(&h);
    let at = settled(&mut h, "edit.export.rangeWorkArea").center();
    click(&mut h, at);
    h.run_steps(2);
    let part = summary(&h);
    assert!(part.contains("0:00:01:00") && part != whole, "work area: {part} (whole: {whole})");
}

/// Hollistic: File ▸ Export... opens the Export window; 720p and 30 fps reach the queued item, and
/// the window then shows the export's progress or result instead of its choices.
#[test]
fn file_export_with_720p_and_30_fps_queues_those_settings() {
    let (mut h, _, _) = harness();
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "file.export", json!({})).unwrap();
    h.run_steps(3);
    assert!(h.state().auto.find("edit.export.ok").is_some(), "File ▸ Export... opened the window");
    let at = settled(&mut h, "edit.export.res.720p").center();
    click(&mut h, at);
    let at = settled(&mut h, "edit.export.fps.30").center();
    click(&mut h, at);
    h.run_steps(2);
    let summary = h.state().auto.find("edit.export.summary").map(|e| e.label.clone()).unwrap_or_default();
    assert!(summary.starts_with("1280x720, 30 fps"), "{summary}");
    let at = settled(&mut h, "edit.export.ok").center();
    click(&mut h, at);
    h.run_steps(2);
    let s = &h.state().session;
    assert_eq!(s.project.render_queue.len(), 1);
    let item = &s.project.render_queue[0];
    let comp = s.project.comp(item.comp).unwrap();
    assert_eq!(item.output.output_size(comp, &item.settings), (1280, 720));
    assert_eq!(item.settings.rate(comp).as_f64(), 30.0);
    assert!(item.settings.frame_rate.is_some(), "30 fps was chosen, not Original");
    assert!(h.state().auto.find("edit.export.ok").is_none(), "the choices gave way to the progress");
    assert!(h.state().auto.find("edit.export.status").is_some(), "the window says how the export goes");
}

/// A new sequence opens the Editing workspace from a built-in workspace; a workspace
/// the user saved under their own name stays; so does the workspace after a saved project opens.
#[test]
fn a_new_sequence_opens_the_editing_workspace_but_a_loaded_project_or_a_custom_workspace_stays() {
    let (mut h, _, _) = harness();
    let ctx = h.ctx.clone();
    h.state_mut().set_workspace("Color");
    h.run_steps(2);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "sequence.new", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().ui.workspace, "Editing", "Composition > New Sequence switches from Color");
    // From another built-in workspace too.
    h.state_mut().set_workspace("Text");
    h.run_steps(2);
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "sequence.new", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().ui.workspace, "Editing");
    // A workspace saved under the user's own name is not left.
    h.state_mut().ui.workspace = "My Layout".into();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "sequence.new", json!({})).unwrap();
    h.run_steps(3);
    assert_eq!(h.state().ui.workspace, "My Layout");
    // Opening a saved project that holds a sequence changes nothing.
    h.state_mut().set_workspace("Effects");
    h.run_steps(2);
    let path = std::env::temp_dir().join(format!("ec-0370-open-{}.ecproj", std::process::id()));
    h.state_mut().session.execute("file.saveAs", json!({"path": path.to_string_lossy()})).unwrap();
    h.state_mut().session.execute("file.newProject", json!({})).unwrap();
    effectcraft_ui_egui::panels::edit_timeline::skip_setup(h.state(), &ctx);
    h.run_steps(3);
    h.state_mut().session.execute("file.open", json!({"path": path.to_string_lossy()})).unwrap();
    h.run_steps(3);
    let _ = std::fs::remove_file(&path);
    assert!(h.state().session.project.comps().any(|(_, c)| c.edit.is_some()), "the saved project has sequences");
    assert_eq!(h.state().ui.workspace, "Effects", "opening a project is not a new sequence");
}

// ---------------------------------------------------------------- caption lanes

/// A sequence with a 10 s movie on V1, a long-mode caption track (on V2) and an empty V3 above it.
fn caption_harness() -> Harness<'static, EffectcraftApp> {
    let (mut h, item) = av_harness(0, None);
    let words: Vec<serde_json::Value> = [
        ("Welcome", 0.2, 0.6),
        ("to", 0.65, 0.75),
        ("the", 0.8, 0.9),
        ("show.", 0.95, 1.4),
        ("Today", 1.8, 2.1),
        ("we", 2.15, 2.25),
        ("talk", 2.3, 2.6),
        ("again.", 2.65, 3.2),
    ]
    .iter()
    .map(|(w, a, b)| json!({"text": w, "start": a, "end": b}))
    .collect();
    let s = &mut h.state_mut().session;
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    s.execute("tracks.add", json!({})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(4);
    h
}

/// Where `id` is once it stops moving: a dialog is placed once egui knows its size, so its first
/// frames are elsewhere (and `find` also reads the frame before).
fn settled(h: &mut Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let mut last = rect(h, id);
    for _ in 0..12 {
        h.run_steps(2);
        let now = rect(h, id);
        if now == last {
            break;
        }
        last = now;
    }
    last
}

/// The caption lane's index (made on top of the sequence's video tracks, so it depends on how many
/// a new sequence gets: Settings > Editing).
fn caption_lane(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.iter().position(|t| t.captions.is_some()).expect("a caption lane")
}

/// The caption layers' ids, by in point.
fn caption_ids(h: &Harness<'_, EffectcraftApp>) -> Vec<u64> {
    let mut v: Vec<_> = h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.caption.is_some()).collect();
    v.sort_by_key(|l| l.in_point);
    v.into_iter().map(|l| l.id.0).collect()
}

/// A caption clip dragged up a track stays on its lane, and the status says why.
#[test]
fn a_caption_clip_dragged_to_another_lane_stays_on_its_lane() {
    let mut h = caption_harness();
    let ids = caption_ids(&h);
    assert!(!ids.is_empty());
    let lane = |h: &Harness<'_, EffectcraftApp>| {
        h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(ids[0])).unwrap().clip.as_ref().unwrap().video
    };
    let cap = caption_lane(&h);
    assert_eq!(lane(&h), Some(cap as u16), "the captions sit on their lane");
    let from = rect(&h, &format!("edit.clip.{}.video", ids[0])).center();
    let to = pos2(from.x, rect(&h, &format!("edit.track.v.{}", cap + 1)).center().y);
    press(&mut h, from);
    glide(&mut h, from, to, 12);
    assert_eq!(h.state().ui.status, "Captions stay on their lane");
    release(&mut h, to);
    assert_eq!(lane(&h), Some(cap as u16), "back on its lane");
    let c = h.state().session.active_comp().unwrap();
    assert!(c.edit.as_ref().unwrap().video_tracks[cap + 1].captions.is_none());
    assert!(c.layers.iter().filter(|l| l.clip.as_ref().is_some_and(|m| m.video == Some(cap as u16 + 1))).count() == 0, "nothing on the track above");
}

/// The caption lane's header menu has one delete row, which asks first; Cancel does
/// nothing, Delete takes the lane, the track and its captions.
#[test]
fn the_caption_lanes_header_menu_asks_before_deleting_the_track() {
    let mut h = caption_harness();
    let n = caption_ids(&h).len();
    assert!(n >= 1);
    let name = h.state_mut().session.execute("captions.info", json!({})).unwrap()["tracks"][0]["name"].as_str().unwrap().to_string();
    let hdr = rect(&h, &format!("edit.track.v.{}", caption_lane(&h)));
    // A plain track keeps its two rows.
    let plain = rect(&h, "edit.track.v.0");
    right_click(&mut h, pos2(plain.min.x + 30.0, plain.center().y));
    assert!(menu_has(&h, "Delete Track") && !menu_has(&h, "Delete Caption Track…"));
    close_menu(&mut h);
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    assert!(menu_has(&h, "Delete Caption Track…"), "the caption lane's row");
    assert!(!menu_has(&h, "Delete Track") && !menu_has(&h, "Delete Track and Its Clips"), "and no other delete row");
    menu_pick(&mut h, &["Delete Caption Track…"]);
    let ask = format!("Delete “{name}” and its {n} captions?");
    assert!(menu_has(&h, &ask), "asks first: {ask}");
    assert_eq!(caption_ids(&h).len(), n, "nothing deleted yet");
    let undo = undo_len(&h);
    let at = settled(&mut h, "edit.captionLane.cancel").center();
    click(&mut h, at);
    assert!(!menu_has(&h, &ask), "the question is closed");
    assert_eq!((caption_ids(&h).len(), undo_len(&h)), (n, undo), "Cancel changed nothing");
    // Again, and Delete.
    right_click(&mut h, pos2(hdr.min.x + 30.0, hdr.center().y));
    let tracks = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    menu_pick(&mut h, &["Delete Caption Track…"]);
    let at = settled(&mut h, "edit.captionLane.delete").center();
    click(&mut h, at);
    let c = h.state().session.active_comp().unwrap();
    assert!(c.captions.is_none() && caption_ids(&h).is_empty(), "the track and its captions are gone");
    assert!(c.edit.as_ref().unwrap().video_tracks.iter().all(|t| t.captions.is_none()));
    assert_eq!(c.edit.as_ref().unwrap().video_tracks.len(), tracks - 1, "the other tracks are left (the empty one above too)");
}

// ---------------------------------------------------------------- the caption lane

/// A sequence with a 10 s movie on V1 and a long-mode caption track on V2, zoomed to 150 px a second
/// (the clips are wide enough to show their ticks). `words`: (text, start, end).
fn captioned(words: &[(&str, f64, f64)]) -> Harness<'static, EffectcraftApp> {
    let (mut h, item) = av_harness(0, None);
    let words: Vec<serde_json::Value> = words.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    let s = &mut h.state_mut().session;
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    s.execute("captions.addTrack", json!({"mode": "long"})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    h.state_mut().ui.timeline.pps = Some(150.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(4);
    h
}

/// Two captions: "Welcome to the show." (0.2-1.4) and "Today we talk again." (1.8-3.2).
const TWO_CAPTIONS: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("we", 2.15, 2.25),
    ("talk", 2.3, 2.6),
    ("again.", 2.65, 3.2),
];

/// The caption layers' ids and their `captions.info` text, by in point.
fn captions_now(h: &mut Harness<'_, EffectcraftApp>) -> Vec<(u64, String)> {
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    info["tracks"][0]["blocks"].as_array().unwrap().iter().filter_map(|b| Some((b["layer"].as_u64()?, b["text"].as_str()?.to_string()))).collect()
}

/// Two clicks in one frame: a double click (the harness's own events each get a frame, past egui's
/// double-click delay).
fn double_click_at(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
    h.run_steps(3);
}

/// The middle of the caption lane's header, where the track menu opens.
fn caption_header(h: &Harness<'_, EffectcraftApp>) -> Pos2 {
    let hdr = rect(h, &format!("edit.track.v.{}", caption_lane(h)));
    pos2(hdr.min.x + 60.0, hdr.center().y)
}

/// The caption lane's header has the CC badge, on that lane only, and its name moves
/// right of it.
#[test]
fn the_caption_lane_header_has_a_cc_badge_on_that_lane_only() {
    let h = captioned(TWO_CAPTIONS);
    let cap = caption_lane(&h);
    let tracks = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.len();
    for lane in 0..tracks {
        assert_eq!(h.state().auto.find(&format!("edit.track.v.{lane}.cc")).is_some(), lane == cap, "V{} badge", lane + 1);
    }
    let (cc, name) = (rect(&h, &format!("edit.track.v.{cap}.cc")), rect(&h, &format!("edit.track.v.{cap}.name")));
    assert!(cc.max.x <= name.min.x, "the name starts after the badge: {cc:?} {name:?}");
    let plain = rect(&h, "edit.track.v.0.name");
    assert!(name.min.x > plain.min.x, "other tracks' names keep their place");
}

/// A caption clip has a tick at each word start (at the timeline's x for the word's
/// time), hovering one says the word and its time, and a clip of another kind has none.
#[test]
fn a_caption_clip_has_a_tick_at_each_word_and_hover_names_the_word() {
    let mut h = captioned(TWO_CAPTIONS);
    let ids = caption_ids(&h);
    assert_eq!(ids.len(), 2);
    let clip = rect(&h, &format!("edit.clip.{}.video", ids[1]));
    for (k, (w, start, _)) in TWO_CAPTIONS[4..].iter().enumerate() {
        let tick = rect(&h, &format!("edit.clip.{}.word.{k}", ids[1]));
        assert!((tick.center().x - x_of(&h, *start)).abs() <= 1.0, "word {k} at {} vs {}", tick.center().x, x_of(&h, *start));
        assert_eq!(h.state().auto.find(&format!("edit.clip.{}.word.{k}", ids[1])).unwrap().label, *w);
        assert!(clip.x_range().expand(1.0).contains(tick.center().x), "inside the clip");
    }
    assert!(h.state().auto.find(&format!("edit.clip.{}.word.4", ids[1])).is_none(), "four words, four ticks");
    let movie = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.caption.is_none()).unwrap().id.0;
    assert!(h.state().auto.find(&format!("edit.clip.{movie}.word.0")).is_none(), "the movie has no word ticks");
    // Hover the third word's tick ("talk").
    let tick = rect(&h, &format!("edit.clip.{}.word.2", ids[1]));
    h.event(Event::PointerMoved(tick.center()));
    h.run_steps(4);
    let tip = h.state().auto.find(&format!("edit.clip.{}.wordTip", ids[1])).map(|e| e.label.clone()).unwrap_or_default();
    assert!(tip.starts_with("talk · "), "the tip names the word and its time: {tip:?}");
    // Away from the ticks the clip shows no tip.
    h.event(Event::PointerMoved(pos2(clip.max.x + 40.0, clip.center().y)));
    h.run_steps(4);
    assert!(h.state().auto.find(&format!("edit.clip.{}.wordTip", ids[1])).is_none(), "no tip away from the ticks");
}

/// With a Push Up transition the later page overlaps the earlier and sits on the
/// lane's overflow row: it draws there, with its ticks, and a click on it picks it.
#[test]
fn a_push_up_transitions_overlapping_caption_sits_on_row_one_and_is_picked_there() {
    let mut h = captioned(TWO_CAPTIONS);
    h.state_mut().session.execute("captions.setAnimation", json!({"transition": {"kind": "pushUp", "frames": 6, "ease": "linear"}})).unwrap();
    h.run_steps(4);
    let ids = caption_ids(&h);
    assert_eq!(ids.len(), 2);
    let comp = h.state().session.active_comp().unwrap();
    let lay = effectcraft_engine::project::edit_sequence::layout(&h.state().session.project, comp);
    let row = |id: u64| lay.bar(effectcraft_engine::project::LayerId(id), effectcraft_engine::project::edit_sequence::BarKind::Video).map(|b| b.row);
    assert_eq!((row(ids[0]), row(ids[1])), (Some(0), Some(1)), "the later page is on the overflow row");
    let (first, later) = (rect(&h, &format!("edit.clip.{}.video", ids[0])), rect(&h, &format!("edit.clip.{}.video", ids[1])));
    assert!(later.min.y > first.min.y, "drawn under the track's own row: {first:?} {later:?}");
    assert!(h.state().auto.find(&format!("edit.clip.{}.word.0", ids[1])).is_some(), "with its ticks");
    // A click on it (past the overlap, on its body) picks it, not the page above.
    click(&mut h, pos2(later.max.x - 20.0, later.center().y));
    assert_eq!(selected(&h), vec![ids[1]]);
}

/// The out edge of a caption snaps to the end of a word (the second-last, here),
/// the trim is the usual one (the Timing offset), and Shift turns the snap off as for every trim.
#[test]
fn trimming_a_caption_edge_snaps_to_a_word_boundary() {
    let mut h = captioned(TWO_CAPTIONS);
    let ids = caption_ids(&h);
    let r = rect(&h, &format!("edit.clip.{}.video", ids[1]));
    let out_before = layer_of(&h, ids[1]).out_point.seconds();
    assert!(near(out_before, 3.7), "{out_before}");
    // "talk" ends at 2.6: the pointer 0.02 s short of it (3 px), 0.07 s from the next word's start.
    let from = pos2(r.max.x - 2.0, r.center().y + 8.0);
    let to = from + vec2(x_of(&h, 2.58) - x_of(&h, 3.7), 0.0);
    drag(&mut h, from, to, Modifiers::SHIFT);
    let free = layer_of(&h, ids[1]).out_point.seconds();
    assert!((free - 2.6).abs() > 0.01, "without the snap it lands on the frame under the pointer, not on the word: {free}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(3);
    assert!(near(layer_of(&h, ids[1]).out_point.seconds(), out_before));
    let r = rect(&h, &format!("edit.clip.{}.video", ids[1]));
    let from = pos2(r.max.x - 2.0, r.center().y + 8.0);
    let to = from + vec2(x_of(&h, 2.58) - x_of(&h, 3.7), 0.0);
    let undo = undo_len(&h);
    drag(&mut h, from, to, Modifiers::NONE);
    let l = layer_of(&h, ids[1]);
    assert!((l.out_point.seconds() - 2.6).abs() < 1e-6, "on the end of \"talk\": {}", l.out_point.seconds());
    assert_eq!(undo_len(&h), undo + 1, "one undo step");
    let meta = l.caption.unwrap();
    assert!((meta.end_offset.seconds() - (2.6 - 3.7)).abs() < 1e-6, "stored as the Timing offset: {}", meta.end_offset.seconds());
    assert_eq!(meta.offset.seconds(), 0.0);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    let b = &info["tracks"][0]["blocks"][1];
    assert!((b["end"].as_f64().unwrap() - 2.6).abs() < 1e-6 && b["overrides"] == json!(["Timing"]), "{b}");
    assert_eq!(b["text"], "Today we talk again.", "the words stay");
}

/// A double-click on a caption clip raises the Captions panel on its Transcript tab
/// with that caption in the editor (not Effect Controls).
#[test]
fn a_double_click_on_a_caption_clip_opens_it_in_the_transcript_editor() {
    let mut h = captioned(TWO_CAPTIONS);
    let ids = caption_ids(&h);
    let r = rect(&h, &format!("edit.clip.{}.video", ids[1]));
    assert!(h.state().auto.find("captions.transcript.edit").is_none());
    double_click_at(&mut h, pos2(r.min.x + r.width() * 0.8, r.center().y + 8.0));
    h.run_steps(4);
    let ed = rect(&h, "captions.transcript.edit");
    let row = rect(&h, "captions.panel.block.1");
    assert!(row.contains_rect(ed), "the editor is in the second caption's row: {row:?} {ed:?}");
}

/// The header menu: Theme ▸ a library theme sets the track's theme in one undo step,
/// Length ▸ Short re-segments, Hide Track hides the captions, and the generic rows are replaced
/// (Height and Delete Caption Track… stay).
#[test]
fn the_caption_lane_menu_sets_the_theme_and_length_and_hides_the_track() {
    let mut h = captioned(TWO_CAPTIONS);
    let at = caption_header(&h);
    right_click(&mut h, at);
    for row in ["Theme", "Length", "Generate for New Clips", "Hide Track", "Lock Track", "Export…", "Height", "Delete Caption Track…"] {
        assert!(menu_has(&h, row), "{row}");
    }
    for row in ["Add Video Track Above", "Rename", "Track Settings…", "Select All Clips on Track", "Close Gaps on Track", "Delete Track"] {
        assert!(!menu_has(&h, row), "{row} is a plain track's row");
    }
    let undo = undo_len(&h);
    menu_pick(&mut h, &["Theme", "Punch"]);
    assert_eq!(undo_len(&h), undo + 1, "one undo step");
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["theme"], "punch");
    // Length ▸ Short: the track re-segments (a few words a page).
    let at = caption_header(&h);
    right_click(&mut h, at);
    let before = captions_now(&mut h).len();
    menu_pick(&mut h, &["Length", "Short"]);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["mode"], "short");
    assert!(captions_now(&mut h).len() >= before);
    // Hide Track: the lane is off and its captions are not shown.
    let at = caption_header(&h);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Hide Track"]);
    let c = h.state().session.active_comp().unwrap();
    assert!(c.edit.as_ref().unwrap().video_tracks[caption_lane(&h)].off, "the lane is hidden");
    assert!(c.layers.iter().filter(|l| l.caption.is_some()).all(|l| !l.switches.video), "and its captions are not shown");
    // A plain track keeps its rows.
    let plain = rect(&h, "edit.track.v.0");
    right_click(&mut h, pos2(plain.min.x + 60.0, plain.center().y));
    assert!(menu_has(&h, "Add Video Track Above") && !menu_has(&h, "Theme"));
}

/// The caption clip menu: Theme ▸ marks every selected caption, Split at Playhead
/// splits at the word under the playhead in one undo step, Merge with Next puts them back, Quote
/// toggles; the rows that make no sense for captions are absent (Speed / Duration…) while a plain
/// clip still has them.
#[test]
fn the_caption_clip_menu_themes_splits_merges_and_leaves_out_speed() {
    let mut h = captioned(TWO_CAPTIONS);
    let ids = caption_ids(&h);
    let centre = |h: &Harness<'_, EffectcraftApp>, id: u64| {
        let r = rect(h, &format!("edit.clip.{id}.video"));
        pos2(r.min.x + r.width() * 0.8, r.center().y + 8.0)
    };
    // The movie keeps its rows.
    let movie = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.caption.is_none()).unwrap().id.0;
    let m = rect(&h, &format!("edit.clip.{movie}.video"));
    right_click(&mut h, pos2(m.center().x, m.center().y + 8.0));
    assert!(menu_has(&h, "Speed / Duration...") && !menu_has(&h, "Merge with Next"), "a plain clip");
    close_menu(&mut h);
    // Theme ▸ on both selected captions.
    h.state_mut().session.execute("layer.select", json!({"layers": ids})).unwrap();
    h.run_steps(2);
    let at = centre(&h, ids[0]);
    right_click(&mut h, at);
    assert!(menu_has(&h, "Theme") && menu_has(&h, "Reset Style") && !menu_has(&h, "Speed / Duration..."), "the caption rows, no Speed");
    let undo = undo_len(&h);
    menu_pick(&mut h, &["Theme", "Punch"]);
    assert_eq!(undo_len(&h), undo + 1);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    let themes: Vec<_> = info["tracks"][0]["blocks"].as_array().unwrap().iter().map(|b| b["theme"].clone()).collect();
    assert_eq!(themes, [json!("punch"), json!("punch")], "both captions are marked");
    // Split at Playhead: 2.4 s is inside "talk", so a page starts there.
    h.state_mut().session.execute("time.set", json!({"time": 2.4})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [ids[1]]})).unwrap();
    h.run_steps(3);
    let at = centre(&h, ids[1]);
    right_click(&mut h, at);
    let undo = undo_len(&h);
    menu_pick(&mut h, &["Split at Playhead"]);
    assert_eq!(undo_len(&h), undo + 1, "one undo step");
    let texts: Vec<String> = captions_now(&mut h).into_iter().map(|c| c.1.to_lowercase()).collect();
    assert_eq!(texts, ["welcome to the show.", "today we", "talk again."], "split before the word under the playhead");
    let now = caption_ids(&h);
    assert_eq!(now.len(), 3);
    assert!(h.state().auto.find(&format!("edit.clip.{}.word.1", now[2])).is_some(), "the new caption has its ticks");
    // Merge with Next puts them back.
    h.state_mut().session.execute("layer.select", json!({"layers": [now[1]]})).unwrap();
    h.run_steps(3);
    let at = centre(&h, now[1]);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Merge with Next"]);
    let texts: Vec<String> = captions_now(&mut h).into_iter().map(|c| c.1.to_lowercase()).collect();
    assert_eq!(texts, ["welcome to the show.", "today we talk again."]);
    // Quote, then Not a Quote.
    let now = caption_ids(&h);
    h.state_mut().session.execute("layer.select", json!({"layers": [now[0]]})).unwrap();
    h.run_steps(3);
    let at = centre(&h, now[0]);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Quote"]);
    let info = h.state_mut().session.execute("captions.info", json!({})).unwrap();
    assert_eq!(info["tracks"][0]["blocks"][0]["quote"], true);
    let at = centre(&h, caption_ids(&h)[0]);
    right_click(&mut h, at);
    assert!(menu_has(&h, "Not a Quote"));
    close_menu(&mut h);
}

/// The ticks follow the words: a caption moved by hand keeps its words and shows them
/// at their new time; a caption trimmed at the start has no tick on the words it no longer shows.
#[test]
fn a_moved_or_trimmed_captions_ticks_follow_its_words() {
    let mut h = captioned(TWO_CAPTIONS);
    let ids = caption_ids(&h);
    // Moved 0.5 s later: the first word "Today" (1.8 s) is now at 2.3 s.
    h.state_mut().session.execute("clip.move", json!({"layers": [ids[1]], "delta": 0.5})).unwrap();
    h.run_steps(4);
    let tick = rect(&h, &format!("edit.clip.{}.word.0", ids[1]));
    assert!((tick.center().x - x_of(&h, 2.3)).abs() <= 1.0, "moved with the caption: {} vs {}", tick.center().x, x_of(&h, 2.3));
    // Back where it was, then trimmed at the start by 0.4 s (in 2.2 s): "Today" (1.8) and "we"
    // (2.15) are before it, and the words stay at their times.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.state_mut().session.execute("clip.trim", json!({"layers": [ids[1]], "edge": "in", "delta": 0.4})).unwrap();
    h.run_steps(4);
    assert!(h.state().auto.find(&format!("edit.clip.{}.word.0", ids[1])).is_none(), "no tick on a word trimmed away");
    assert!(h.state().auto.find(&format!("edit.clip.{}.word.1", ids[1])).is_none());
    let tick = rect(&h, &format!("edit.clip.{}.word.2", ids[1]));
    assert!((tick.center().x - x_of(&h, 2.3)).abs() <= 1.0, "\"talk\" keeps its place: {}", tick.center().x);
}

/// Zoomed out, where the caption clips are too narrow for their ticks (which used to
/// be the only reader of the lane's `captions.info`), the caption clip menu still reads the
/// current words after an edit: Split at Playhead and Merge with Next were greyed out.
#[test]
fn a_narrow_caption_clips_menu_reads_the_words_after_an_edit() {
    let mut h = captioned(TWO_CAPTIONS);
    h.state_mut().ui.timeline.pps = Some(15.0);
    h.run_steps(3);
    let ids = caption_ids(&h);
    assert!(h.state().auto.find(&format!("edit.clip.{}.word.0", ids[1])).is_none(), "too narrow for ticks");
    // A new revision, then the playhead inside "talk" and the second caption selected.
    h.state_mut().session.bump();
    h.state_mut().session.execute("time.set", json!({"time": 2.4})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [ids[1]]})).unwrap();
    h.run_steps(3);
    let r = rect(&h, &format!("edit.clip.{}.video", ids[1]));
    right_click(&mut h, pos2(r.center().x, r.center().y + 8.0));
    let undo = undo_len(&h);
    menu_pick(&mut h, &["Split at Playhead"]);
    assert_eq!(undo_len(&h), undo + 1, "the row was enabled and split");
    let texts: Vec<String> = captions_now(&mut h).into_iter().map(|c| c.1.to_lowercase()).collect();
    assert_eq!(texts, ["welcome to the show.", "today we", "talk again."]);
}

/// Generate for New Clips on one caption lane captions the clips no other caption
/// track reads; the clip another track captions stays there (it used to join this track too, so
/// both lanes showed its words).
#[test]
fn generate_for_new_clips_leaves_another_tracks_clips_alone() {
    use effectcraft_engine::project::captions::SourceKey;
    use effectcraft_engine::project::{ItemId, LayerSource};
    let mut h = captioned(TWO_CAPTIONS);
    let s = &mut h.state_mut().session;
    let first = s.active_comp().unwrap().layers.iter().find_map(|l| match l.source {
        LayerSource::Footage { item } => Some(item),
        _ => None,
    });
    let first = first.unwrap();
    let second = ItemId(s.execute("file.import", json!({"paths": ["/av/b.mp4"]})).unwrap()["items"][0].as_u64().unwrap());
    let third = ItemId(s.execute("file.import", json!({"paths": ["/av/c.mp4"]})).unwrap()["items"][0].as_u64().unwrap());
    for (item, at) in [(second, 12.0), (third, 24.0)] {
        s.execute("clip.add", json!({"item": item.0, "lane": 0, "time": at})).unwrap();
        let words = json!([{"text": "Other", "start": 0.2, "end": 0.6}, {"text": "words.", "start": 0.7, "end": 1.2}]);
        s.execute("captions.setTranscript", json!({"item": item.0, "words": words, "covered": [[0, 10]]})).unwrap();
    }
    let b = s.execute("captions.addTrack", json!({"mode": "long"})).unwrap()["track"].as_u64().unwrap();
    let cid = s.active_comp_id().unwrap();
    // Track A reads the first movie, track B the second; the third is new to both.
    let key = |item: ItemId| SourceKey::Footage { item, track: 0 };
    s.edit("sources", None, |proj, _| {
        let caps = proj.comp_mut(cid).and_then(|c| c.captions.as_mut()).unwrap();
        for t in caps.tracks.iter_mut() {
            t.sources = vec![if t.id == b { key(second) } else { key(first) }];
        }
        Ok(())
    })
    .unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(2);
    h.state_mut().dialog = None; // (the files are not on disk: the missing-footage notice)
    h.run_steps(2);
    let a = h.state().session.active_comp().unwrap().captions.as_ref().unwrap().tracks.iter().find(|t| t.id != b).unwrap().id;
    let lane = h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks.iter().position(|t| t.captions == Some(a)).unwrap();
    let hdr = rect(&h, &format!("edit.track.v.{lane}"));
    right_click(&mut h, pos2(hdr.min.x + 60.0, hdr.center().y));
    menu_pick(&mut h, &["Generate for New Clips"]);
    let sources =
        |h: &Harness<'_, EffectcraftApp>, id: u64| h.state().session.active_comp().unwrap().captions.as_ref().unwrap().track(id).unwrap().sources.clone();
    assert_eq!(sources(&h, a), vec![key(first), key(third)], "the new clip joins A, B's clip doesn't");
    assert_eq!(sources(&h, b), vec![key(second)]);
}

// ---- gesture edge cases

/// A revision bump that is no edit (a render-queue item, a finished offload job, a
/// footage relink) before a move's first step ended the drag: the clip no longer followed.
#[test]
fn a_revision_bump_before_the_first_step_keeps_the_drag() {
    let (mut h, a, _) = harness();
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    let dx = x_of(&h, 3.0) - x_of(&h, 0.0);
    press(&mut h, from);
    // Down within the track: the drag starts, nothing moves yet.
    glide(&mut h, from, from + vec2(0.0, 10.0), 5);
    assert_eq!(spans(&h, a), vec![(0.0, 4.0)]);
    h.state_mut().session.bump();
    h.step();
    glide(&mut h, from + vec2(0.0, 10.0), from + vec2(dx, 10.0), 6);
    release(&mut h, from + vec2(dx, 10.0));
    assert!(near(spans(&h, a)[0].0, 3.0), "the clip followed: {:?}", spans(&h, a));
    assert_eq!(undo_len(&h), steps + 1, "one undo step");
}

/// An agent's `comp.open` mid-drag ends the gesture in its own sequence: its drop
/// step runs there and no merge key is left set, so the next edit is a step of its own.
#[test]
fn a_comp_switch_mid_drag_ends_the_gesture_with_its_drop_step() {
    let (mut h, a, b) = harness();
    let master = h.state().session.active_comp_id().unwrap().0;
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    let dx = x_of(&h, 3.0) - x_of(&h, 0.0);
    press(&mut h, from);
    glide(&mut h, from, from + vec2(dx, 0.0), 6);
    assert!(near(spans(&h, a)[0].0, 3.0), "{:?}", spans(&h, a));
    assert!(h.state().session.history.merge_key.is_some(), "the drag's step is open");
    h.state_mut().session.execute("comp.open", json!({"comp": b})).unwrap();
    h.run_steps(2);
    assert_eq!(h.state().session.history.merge_key, None, "no merge key left set");
    let drop = h.state().session.journal.iter().rev().find(|(c, _)| c == "clip.move").map(|(_, p)| p.clone()).unwrap();
    assert_eq!((drop["resolve"].as_bool(), drop["comp"].as_u64()), (Some(true), Some(master)), "the drop step ran in the sequence: {drop}");
    glide(&mut h, from + vec2(dx, 0.0), from + vec2(dx * 2.0, 0.0), 4);
    release(&mut h, from + vec2(dx * 2.0, 0.0));
    h.state_mut().session.execute("comp.open", json!({"comp": master})).unwrap();
    h.run_steps(2);
    assert!(near(spans(&h, a)[0].0, 3.0), "{:?}", spans(&h, a));
    assert_eq!(undo_len(&h), steps + 1, "the drag is one undo step");
    let id = clip_ids(&h, a)[0];
    h.state_mut().session.execute("clip.move", json!({"layers": [id], "delta": 1.0})).unwrap();
    assert_eq!(undo_len(&h), steps + 2, "the next edit is its own step");
}

// ---------------------------------------------------------------- the Edit Timeline scope

/// Rebind a binding key in the shortcut editor's way (`shortcuts.set`).
fn rebind(h: &mut Harness<'_, EffectcraftApp>, binding: &str, keys: &[&str]) {
    h.state_mut().session.execute("shortcuts.set", json!({"command": binding, "keys": keys})).unwrap();
    h.run_steps(2);
}

/// S splits in the Edit view; after Split is rebound to X in the Edit Timeline scope, X
/// splits there and S does nothing there (rebinding Reveal Scale never moved Split again either).
/// The Layer view half (S revealing Scale there) went with the layer timeline.
#[test]
fn rebinding_split_moves_the_edit_key_only() {
    let (mut h, a, _) = harness();
    h.state_mut().ui.focused = PanelKind::Timeline;
    set_time(&mut h, 1.0);
    key(&mut h, Key::S, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 2, "S splits in the Edit view");
    rebind(&mut h, "Edit Timeline: clip.split", &["X"]);
    set_time(&mut h, 2.0);
    key(&mut h, Key::S, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 2, "S does nothing there now: {:?}", spans(&h, a));
    assert!(h.state().ui.status.is_empty(), "{}", h.state().ui.status);
    key(&mut h, Key::X, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 3, "X splits");
    // The other way round: rebinding Reveal Scale leaves the Edit view's Split alone.
    rebind(&mut h, "timeline.reveal.scale", &["Alt+Q"]);
    rebind(&mut h, "Edit Timeline: clip.split", &["S"]);
    h.run_steps(2);
    set_time(&mut h, 3.0);
    key(&mut h, Key::S, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 4, "S still splits");
    key(&mut h, Key::Q, Modifiers::ALT);
    assert_eq!(spans(&h, a).len(), 4, "Reveal Scale's new key does not split");
}

/// J / K / L shuttle; rebinding Previous Keyframe doesn't change J in the Edit view.
#[test]
fn jkl_shuttle_whatever_previous_keyframe_is_bound_to() {
    let (mut h, _, _) = harness();
    h.state_mut().ui.focused = PanelKind::Timeline;
    rebind(&mut h, "time.previousKey", &["Alt+Q"]);
    set_time(&mut h, 20.0);
    key(&mut h, Key::J, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), -1, "J still shuttles backwards");
    key(&mut h, Key::K, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 0);
    key(&mut h, Key::Q, Modifiers::ALT);
    assert_eq!(shuttle_rate(&h), 0, "Previous Keyframe's key doesn't shuttle");
    key(&mut h, Key::L, Modifiers::NONE);
    assert_eq!(shuttle_rate(&h), 1);
}

/// C picks the Razor and V the Selection tool in the Edit view; C in the Layer view is
/// still the Camera tool.
#[test]
fn c_and_v_pick_the_edit_tools_only_in_the_edit_view() {
    let (mut h, a, _) = harness();
    h.state_mut().ui.focused = PanelKind::Timeline;
    let razor = |h: &mut Harness<'_, EffectcraftApp>| {
        let at = pos2(x_of(h, 2.0), clip_rect(h, a, 0).center().y);
        h.event(Event::PointerMoved(at));
        h.run_steps(3);
        h.state().auto.find("edit.razor.guide").is_some()
    };
    assert!(!razor(&mut h));
    key(&mut h, Key::C, Modifiers::NONE);
    assert!(razor(&mut h), "C picks the Razor");
    assert!(!format!("{:?}", h.state().ui.tool).contains("Orbit"), "C is not the Camera tool here");
    key(&mut h, Key::V, Modifiers::NONE);
    assert!(!razor(&mut h), "V picks Select");
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap(); // A plain comp (the Layer view before)
    h.run_steps(2);
    key(&mut h, Key::C, Modifiers::NONE);
    assert!(format!("{:?}", h.state().ui.tool).contains("Orbit"), "C is the Camera tool: {:?}", h.state().ui.tool);
}

/// The Delete row is rebindable too, and a Delete the row no longer has removes nothing.
#[test]
fn delete_follows_the_edit_scope() {
    let (mut h, a, _) = harness();
    h.state_mut().ui.focused = PanelKind::Timeline;
    let id = clip_ids(&h, a)[0];
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    rebind(&mut h, "Edit Timeline: clip.delete", &["Alt+D"]);
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(spans(&h, a).len(), 1, "Delete no longer removes the clip");
    key(&mut h, Key::D, Modifiers::ALT);
    assert!(spans(&h, a).is_empty(), "the new key does");
}

/// With a mask point selected the Edit view's Timeline keys still
/// work: Alt+Right nudges the clip and Down jumps to the next edit.
#[test]
fn scope_keys_work_with_a_mask_point_selected() {
    use effectcraft_engine::VertexRef;
    use effectcraft_engine::project::LayerId;
    let (mut h, a, _) = harness();
    h.state_mut().ui.focused = PanelKind::Timeline;
    let id = clip_ids(&h, a)[0];
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    set_time(&mut h, 1.0);
    h.state_mut().session.state.selected_vertices = vec![VertexRef { layer: LayerId(id), mask: Default::default(), index: 0 }];
    key(&mut h, Key::ArrowRight, Modifiers::ALT);
    let s = spans(&h, a);
    assert!(near(s[0].0, 1.0 / FPS) && near(s[0].1, 4.0 + 1.0 / FPS), "Alt+Right nudges the clip one frame: {s:?}");
    key(&mut h, Key::ArrowDown, Modifiers::NONE);
    assert!(near(time(&h), 4.0 + 1.0 / FPS), "Down goes to the next edit point: {}", time(&h));
}

// ---------------------------------------------------------------- clip wording from the menu bar and keys

fn last_label(h: &Harness<'_, EffectcraftApp>) -> String {
    h.state().session.history.undo.last().map(|u| u.0.clone()).unwrap_or_default()
}

/// In the Edit view Ctrl+Alt+R on a clip records "Reverse Clip" (the Edit Timeline scope's key),
/// the menu bar's Time-Reverse Layer and the other Layer ▸ Time commands say "clip" too; in the Layer view
/// the key records the layer command, now also named "Reverse Clip".
#[test]
fn the_edit_view_runs_the_clip_wording_of_the_layer_time_commands() {
    let (mut h, a, _) = harness();
    h.state_mut().ui.focused = PanelKind::Timeline;
    let id = clip_ids(&h, a)[0];
    h.state_mut().session.execute("layer.select", json!({"layers": [id]})).unwrap();
    h.run_steps(2);
    key(&mut h, Key::R, Modifiers::COMMAND | Modifiers::ALT);
    assert_eq!(last_label(&h), "Reverse Clip", "the key");
    // The menu bar's command (and so the toolbar's and an unfocused key's) is rerouted.
    h.state_mut().ui.focused = PanelKind::EffectControls;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "layer.timeReverse", json!({})).unwrap();
    assert_eq!(last_label(&h), "Reverse Clip", "the menu bar");
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "layer.freezeFrame", json!({})).unwrap();
    assert_eq!(last_label(&h), "Freeze Clip Frame");
    // An agent that asks for the layer command with parameters gets it.
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "layer.timeReverse", json!({"layers": [id]})).unwrap();
    assert_eq!(last_label(&h), "Reverse Clip");
    // Rebinding the scope's Reverse Clip key: the old key does nothing in the Edit view.
    h.state_mut().ui.focused = PanelKind::Timeline;
    rebind(&mut h, "Edit Timeline: clip.reverse", &["Alt+Q"]);
    let steps = h.state().session.history.undo.len();
    key(&mut h, Key::R, Modifiers::COMMAND | Modifiers::ALT);
    assert_eq!(h.state().session.history.undo.len(), steps, "the old key does nothing now");
    key(&mut h, Key::Q, Modifiers::ALT);
    assert_eq!(last_label(&h), "Reverse Clip");
    // The Layer view keeps the layer command.
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap(); // A plain comp (the Layer view before)
    h.run_steps(2);
    key(&mut h, Key::R, Modifiers::COMMAND | Modifiers::ALT);
    assert_eq!(last_label(&h), "Reverse Clip");
}

/// Help ▸ Edit View Help... (`help.editView`) opens the embedded page in a window that draws
/// every heading of `docs/editing.md`; the menu row is in the Help menu.
#[test]
fn help_edit_view_help_shows_every_heading_of_the_page() {
    use effectcraft_ui_egui::panels::edit_help::{self, Block};
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    let rows = effectcraft_engine::menus::menu_bar();
    let help = rows
        .iter()
        .find_map(|n| match n {
            effectcraft_engine::menus::MenuNode::Submenu { label, children } if label == "Help" => Some(children),
            _ => None,
        })
        .expect("a Help menu");
    assert!(
        help.iter().any(|n| matches!(n, effectcraft_engine::menus::MenuNode::Item(e) if e.command == "help.editView" && e.label == "Edit View Help...")),
        "the Help row exists"
    );
    assert!(!edit_help::is_open(&h.ctx));
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "help.editView", json!({})).unwrap();
    h.run_steps(4);
    assert!(edit_help::is_open(&h.ctx), "the window opens");
    assert!(h.state().auto.find("help.editView.window").is_some());
    let headings: Vec<String> = edit_help::blocks(include_str!("../../../../docs/editing.md"))
        .into_iter()
        .filter_map(|b| if let Block::Heading(_, t) = b { Some(t) } else { None })
        .collect();
    assert!(headings.len() >= 6, "{headings:?}");
    for t in &headings {
        // ("Captions" also names a dock tab of the Editing workspace.)
        assert!(egui_kittest::kittest::Queryable::query_all_by_label(&h, t.as_str()).next().is_some(), "the heading `{t}` is drawn");
    }
}

/// A file dropped on the window (egui hands it over as a dropped file).
#[derive(Debug)]
struct OsFile(std::path::PathBuf);

impl egui::DroppedFile for OsFile {
    fn path(&self) -> &std::path::Path {
        &self.0
    }
    fn bytes(&self) -> Result<Vec<u8>, String> {
        Err("not read".into())
    }
}

/// Files dropped from the OS onto the window.
fn os_drop(h: &mut Harness<'_, EffectcraftApp>, names: &[&str]) {
    for n in names {
        h.input_mut().dropped_files.push(std::sync::Arc::new(OsFile(std::env::temp_dir().join(n))));
    }
}

/// A drop from Explorer arrives with no pointer position (an OLE drag sends no mouse move
/// and leaving the window set the pointer to gone). It becomes a clip at the first position that
/// follows, and is only imported when none does.
#[test]
fn an_explorer_drop_without_a_pointer_lands_at_the_next_known_position() {
    let (mut h, _) = av_harness(0, None);
    let before = layer_count(&h);
    let v2 = rect(&h, "edit.track.v.1");
    let at = pos2(x_of(&h, 12.0), v2.center().y);
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    h.event(Event::PointerGone);
    h.run_steps(2);
    os_drop(&mut h, &["explorer-drop.mp4"]);
    h.step();
    h.event(Event::PointerMoved(at));
    for _ in 0..200 {
        if layer_count(&h) > before {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    assert_eq!(layer_count(&h), before + 1, "the clip arrived");
    let c = h.state().session.active_comp().unwrap();
    let l = c.layers.iter().find(|l| l.name == "explorer-drop.mp4").expect("named after the file");
    assert!(near(l.in_point.seconds(), 12.0), "{}", l.in_point.seconds());
    assert_eq!(l.clip.as_ref().unwrap().video, Some(1), "on V2");

    // No position within the wait: imported only.
    let (mut h, _) = av_harness(0, None);
    let (before, items) = (layer_count(&h), h.state().session.project.items.len());
    h.event(Event::PointerGone);
    h.run_steps(2);
    os_drop(&mut h, &["explorer-only.mp4"]);
    for _ in 0..60 {
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    assert!(h.state().session.project.items.len() > items, "imported");
    assert_eq!(layer_count(&h), before, "no clip without a place to put it");
}

/// A second drop while one waits for a position joins it (it replaced it: the first
/// drop's files were lost).
#[test]
fn a_second_explorer_drop_while_one_waits_joins_it() {
    let (mut h, _) = av_harness(0, None);
    let before = layer_count(&h);
    let v2 = rect(&h, "edit.track.v.1");
    let at = pos2(x_of(&h, 12.0), v2.center().y);
    h.event(Event::PointerGone);
    h.run_steps(2);
    os_drop(&mut h, &["explorer-a.mp4"]);
    h.step();
    os_drop(&mut h, &["explorer-b.mp4"]);
    h.step();
    h.event(Event::PointerMoved(at));
    for _ in 0..200 {
        if layer_count(&h) >= before + 2 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    let names: Vec<String> = h.state().session.active_comp().unwrap().layers.iter().map(|l| l.name.clone()).collect();
    assert!(names.iter().any(|n| n == "explorer-a.mp4") && names.iter().any(|n| n == "explorer-b.mp4"), "both drops arrived: {names:?}");
}

/// Three files dropped from Explorer onto a track are one "Add Clips" undo step,
/// end to end; one Undo removes all three (it removed only the last one).
#[test]
fn an_explorer_drop_of_three_files_is_one_undo_step() {
    let (mut h, _) = av_harness(0, None);
    let before = layer_count(&h);
    let v2 = rect(&h, "edit.track.v.1");
    let at = pos2(x_of(&h, 12.0), v2.center().y);
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    os_drop(&mut h, &["drop3-a.mp4", "drop3-b.mp4", "drop3-c.mp4"]);
    for _ in 0..200 {
        if layer_count(&h) >= before + 3 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    assert_eq!(layer_count(&h), before + 3, "the three clips arrived");
    let starts: Vec<f64> = ["drop3-a.mp4", "drop3-b.mp4", "drop3-c.mp4"]
        .iter()
        .map(|n| h.state().session.active_comp().unwrap().layers.iter().find(|l| &l.name == n).map(|l| l.in_point.seconds()).unwrap_or(f64::NAN))
        .collect();
    assert!(near(starts[0], 12.0) && near(starts[1], 22.0) && near(starts[2], 32.0), "end to end: {starts:?}");
    let last = h.state().session.history.undo.last().map(|(label, _)| label.clone());
    assert_eq!(last.as_deref(), Some("Add Clips"));
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(1);
    assert_eq!(layer_count(&h), before, "one Undo removed all three");
}

/// A 3D model dropped from Explorer with two movies stays out of the batch (it
/// can't be a clip) instead of failing it: the movies still land, end to end, in one undo step.
#[test]
fn an_explorer_drop_with_a_3d_model_still_adds_the_movies() {
    let (mut h, _) = av_harness(0, None);
    let before = layer_count(&h);
    let v2 = rect(&h, "edit.track.v.1");
    let at = pos2(x_of(&h, 12.0), v2.center().y);
    h.event(Event::PointerMoved(at));
    h.run_steps(2);
    os_drop(&mut h, &["dropm-a.mp4", "dropm-model.glb", "dropm-b.mp4"]);
    let model_in = |h: &Harness<'_, EffectcraftApp>| h.state().session.project.find_by_name("dropm-model.glb").is_some();
    for _ in 0..200 {
        if layer_count(&h) >= before + 2 || (model_in(&h) && h.state().session.tasks.is_empty()) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
        h.run_steps(1);
    }
    h.run_steps(2);
    assert!(model_in(&h), "the model was imported");
    assert_eq!(layer_count(&h), before + 2, "the two movies arrived");
    let start = |n: &str| h.state().session.active_comp().unwrap().layers.iter().find(|l| l.name == n).map(|l| l.in_point.seconds()).unwrap_or(f64::NAN);
    assert!(near(start("dropm-a.mp4"), 12.0) && near(start("dropm-b.mp4"), 22.0), "end to end, no gap for the model");
    let last = h.state().session.history.undo.last().map(|(label, _)| label.clone());
    assert_eq!(last.as_deref(), Some("Add Clips"));
}

/// The sound bar's clip menu leaves out the picture rows (Masks, Transform, Blending
/// Mode, Smooth Motion, Motion Blur, 3D Layer, Freeze Frame); the picture bar keeps them.
#[test]
fn the_sound_bar_menu_has_no_picture_rows() {
    let _turn = crate::common::turn();
    let (mut h, _item) = av_harness(0, None);
    let id = h.state().session.active_comp().unwrap().layers.iter().next().unwrap().id.0;
    const PICTURE: [&str; 6] = ["Masks", "Transform", "Blending Mode", "Smooth Motion", "3D Clip", "Freeze Frame"];
    let video = rect(&h, &format!("edit.clip.{id}.video")).center();
    right_click(&mut h, video);
    let on_picture: Vec<bool> = PICTURE.iter().map(|r| menu_has(&h, r)).collect();
    assert!(on_picture.iter().all(|b| *b), "the picture bar keeps them: {on_picture:?}");
    close_menu(&mut h);
    let sound = rect(&h, &format!("edit.clip.{id}.audio")).center();
    right_click(&mut h, sound);
    for r in PICTURE {
        assert!(!menu_has(&h, r), "{r} is not in the sound bar's menu");
    }
    assert!(menu_has(&h, "Clip Settings…") && menu_has(&h, "Move to Track Below"), "the rest stays");
}

/// A double-click on a Title clip in the Edit timeline starts editing its text.
#[test]
fn a_double_click_on_a_title_clip_enters_text_editing() {
    let (mut h, _, _) = harness();
    let title = h.state_mut().session.execute("clip.addTitle", json!({"text": "Hello", "time": 5.0, "duration": 3.0})).unwrap()["layer"].as_u64().unwrap();
    h.run_steps(4);
    let r = rect(&h, &format!("edit.clip.{title}.video"));
    assert!(h.state().session.state.text_edit.is_none());
    let at = pos2(r.min.x + r.width() * 0.5, r.center().y + 8.0);
    // A first click puts the keyboard focus in the Timeline (a press there ends a text edit, as it
    // should); the double click that follows is then the only thing happening in its frame.
    click(&mut h, at);
    double_click_at(&mut h, at);
    let journal: Vec<_> = h.state().session.journal.iter().rev().take(6).map(|(c, _)| c.clone()).collect();
    assert_eq!(h.state().session.state.text_edit.as_ref().map(|e| e.layer.0), Some(title), "the title is being edited; journal {journal:?}");
}

/// New ▸ Solid in an empty track's menu makes a black solid that
/// spans the sequence's clips (a background); on a track with clips it stays at the click, 5 s.
#[test]
fn new_solid_on_an_empty_track_spans_the_sequence() {
    let (mut h, a, _) = harness();
    let clip = clip_rect(&h, a, 0);
    let v2 = rect(&h, "edit.track.v.1");
    let solids = |h: &Harness<'_, EffectcraftApp>| -> Vec<(f64, f64)> {
        let s = &h.state().session;
        let c = s.active_comp().unwrap();
        c.layers
            .iter()
            .filter(|l| matches!(l.source, effectcraft_engine::project::LayerSource::Solid { .. }) && l.clip.is_some())
            .map(|l| (l.in_point.seconds(), l.out_point.seconds()))
            .collect()
    };
    right_click(&mut h, pos2(clip.center().x, v2.center().y));
    menu_pick(&mut h, &["New", "Color clip"]);
    assert_eq!(solids(&h), vec![(0.0, 4.0)], "the empty V2: the clips' span ({})", h.state().ui.status);
    // A track with a clip: at the click, the still length.
    h.run_steps(3);
    let at = pos2(clip.max.x + 60.0, clip.center().y);
    right_click(&mut h, at);
    menu_pick(&mut h, &["New", "Color clip"]);
    let all = solids(&h);
    assert_eq!(all.len(), 2, "{all:?} {}", h.state().ui.status);
    assert!(all.iter().any(|(a, b)| *a > 4.0 && (b - a - 5.0).abs() < 1e-6), "{all:?}");
}

/// A marker with a duration shows its range on the Edit ruler (a bar under the tab row, as wide as
/// the duration), its comment is cut to that range, and the comment stays above the time labels.
#[test]
fn a_ruler_marker_with_a_duration_draws_its_range_and_keeps_off_the_time_labels() {
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    h.state_mut()
        .session
        .execute(
            "markers.set",
            json!({"new": true, "time": 2.0, "duration": 25.0, "comment": "a long comment that would run on past the end of a short range"}),
        )
        .unwrap();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 20.0, "comment": "plain"})).unwrap();
    h.run_steps(3);
    let ruler = rect(&h, "edit.ruler");
    let bar = rect(&h, "edit.marker.0.range");
    let want = x_of(&h, 27.0) - x_of(&h, 2.0);
    assert!((bar.width() - want).abs() < 1.5, "the bar is 25 s of ruler wide: {} vs {want}", bar.width());
    assert!((bar.min.x - x_of(&h, 2.0)).abs() < 1.5);
    assert!(bar.min.y > ruler.min.y + 9.0, "under the tab row");
    for i in 0..2 {
        let label = rect(&h, &format!("edit.marker.{i}"));
        assert!(label.max.y <= ruler.min.y + 12.5, "marker {i}'s label stays above the time labels (row from +16): {label:?}");
    }
    // The label is cut to the range: a 1 s marker has no room for text (the tab alone).
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 10.0, "duration": 0.5, "comment": "short range"})).unwrap();
    h.run_steps(3);
    let tab_only = h.state().session.active_comp().unwrap().markers.iter().position(|m| m.time.seconds() == 10.0).unwrap();
    assert!(rect(&h, &format!("edit.marker.{tab_only}")).width() <= 9.0, "no text outside a short range");
}

/// The gap menu's Fill with Black Solid after the last clip fills to the sequence end.
#[test]
fn the_gap_menu_fills_the_empty_tail_to_the_sequence_end() {
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    let bar = rect(&h, &format!("edit.clip.{}.video", h.state().session.active_comp().unwrap().layers[0].id.0));
    let at = pos2(x_of(&h, 10.0), bar.center().y);
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
    egui_kittest::kittest::Queryable::get_by_label(&h, "Fill with Black Color Clip").click();
    h.run_steps(3);
    let c = h.state().session.active_comp().unwrap();
    let solid = c.layers.iter().find(|l| l.in_point.seconds() > 3.9).expect("a solid after the clip");
    assert_eq!((solid.in_point.seconds(), solid.out_point.seconds()), (4.0, 30.0), "{}", h.state().ui.status);
}

/// A drag past egui's threshold that ends under half a frame from where
/// it began moved nothing, silently; it now moves one frame toward the pointer. with
/// snapping off (on, the clip at 0 s is held by the 0 s candidate) and an exact frame (`near`
/// allows one either way, so the check passed without the nudge too).
#[test]
fn a_drag_under_half_a_frame_still_moves_one_frame() {
    let (mut h, a, _) = harness();
    h.state_mut().session.state.snapping = false;
    h.state_mut().ui.timeline.pps = Some(900.0); // a frame is 30 px wide: 7 px is under half of it
    h.run_steps(3);
    let from = clip_rect(&h, a, 0).center();
    drag(&mut h, from, from + vec2(7.0, 0.0), Modifiers::NONE);
    let s = spans(&h, a);
    assert!((s[0].0 - 1.0 / FPS).abs() < 1e-6, "moved one frame: {s:?}");
}

/// The one-frame nudge respects snapping. B butted against A, dragged 7 px
/// toward it (inside the 8 px snapping reach), stays where snapping held it: the nudge moved it a
/// frame onto A.
#[test]
fn a_sub_frame_drag_held_by_snapping_moves_nothing() {
    let (mut h, a, b) = harness();
    // A cut to 1 s so that B, butted after it, is on screen at 900 px a second.
    let ida = clip_ids(&h, a)[0];
    h.state_mut().session.execute("clip.trim", json!({"layers": [ida], "edge": "out", "delta": -3.0})).unwrap();
    add_b(&mut h, b, 0, 1.0);
    h.state_mut().ui.timeline.pps = Some(900.0);
    h.run_steps(3);
    let steps = undo_len(&h);
    let r = clip_rect(&h, b, 0);
    let from = pos2(r.min.x + 20.0, r.center().y);
    drag(&mut h, from, from - vec2(7.0, 0.0), Modifiers::NONE);
    assert_eq!(spans(&h, a), vec![(0.0, 1.0)], "A keeps its last frame");
    assert_eq!(spans(&h, b), vec![(1.0, 5.0)], "B stays butted");
    assert_eq!(undo_len(&h), steps, "no step");
}

/// A press held past egui's click time starts a drag; its 3 px of tremor
/// (under egui's 6 px click distance) is no move.
#[test]
fn a_long_press_with_a_few_pixels_of_tremor_moves_nothing() {
    let (mut h, a, _) = harness();
    h.state_mut().session.state.snapping = false;
    h.state_mut().ui.timeline.pps = Some(900.0);
    h.run_steps(3);
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    press(&mut h, from);
    h.run_steps(5); // 1.25 s held (kittest steps a quarter second)
    glide(&mut h, from, from + vec2(3.0, 0.0), 3);
    release(&mut h, from + vec2(3.0, 0.0));
    assert_eq!(spans(&h, a), vec![(0.0, 4.0)]);
    assert_eq!(undo_len(&h), steps, "no step");
}

/// Escape cancels a sub-frame drag too: the drop adds no one-frame step.
#[test]
fn an_escape_cancelled_sub_frame_drag_moves_nothing() {
    let (mut h, a, _) = harness();
    h.state_mut().session.state.snapping = false;
    h.state_mut().ui.timeline.pps = Some(900.0);
    h.run_steps(3);
    let steps = undo_len(&h);
    let from = clip_rect(&h, a, 0).center();
    press(&mut h, from);
    glide(&mut h, from, from + vec2(7.0, 0.0), 6);
    key(&mut h, Key::Escape, Modifiers::NONE);
    release(&mut h, from + vec2(7.0, 0.0));
    assert_eq!(spans(&h, a), vec![(0.0, 4.0)]);
    assert_eq!(undo_len(&h), steps, "no step");
}

/// A double-click on a clip's name opens an inline field; Enter commits it as
/// `layer.rename` (one undo step), the bar shows the new name. Enter on a selected clip opens the
/// field too, and Escape cancels it.
#[test]
fn a_clip_renames_in_place_by_double_click_and_enter() {
    let _turn = crate::common::turn();
    let (mut h, a, _) = harness();
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).unwrap().id;
    let name = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(id).unwrap().name.clone();
    assert_eq!(name(&h), "A");
    let r = rect(&h, &format!("edit.clip.{}.name", id.0));
    let at = r.center();
    click(&mut h, at);
    double_click_at(&mut h, at);
    h.event(Event::Text("Intro".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!(name(&h), "Intro");
    assert!(h.state().auto.find(&format!("edit.clip.{}.name", id.0)).is_some(), "the bar shows it");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(name(&h), "A", "one undo step");

    // Enter on the selected clip opens the field; Escape cancels it.
    h.state_mut().session.execute("layer.select", json!({"layers": [id.0]})).unwrap();
    h.run_steps(3);
    let at = rect(&h, &format!("edit.clip.{}.video", id.0)).center();
    click(&mut h, at);
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.event(Event::Text("Nope".into()));
    h.step();
    key(&mut h, Key::Escape, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!(name(&h), "A", "Escape cancels");
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.event(Event::Text("Outro".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!(name(&h), "Outro");
}

/// An adjustment clip (drawn on the FX row) renames in place too; the field
/// used to be drawn only on picture and sound bars, so the double-click opened nothing.
#[test]
fn an_adjustment_clip_renames_in_place() {
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    let adj = h.state_mut().session.execute("clip.addLayer", json!({"kind": "adjustment", "time": 6.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    let name =
        |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(adj)).unwrap().name.clone();
    let at = rect(&h, &format!("edit.clip.{adj}.name")).center();
    click(&mut h, at);
    double_click_at(&mut h, at);
    h.event(Event::Text("Grade".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!(name(&h), "Grade");
}

/// Enter in the Edit view with an effect selected in Effect Controls renames
/// the effect there, not the clip.
#[test]
fn enter_on_a_selected_effect_in_the_edit_view_renames_the_effect() {
    let _turn = crate::common::turn();
    let (mut h, a, _) = harness();
    let id = h.state().session.active_comp().unwrap().layers.iter().find(|l| l.source.item().map(|i| i.0) == Some(a)).unwrap().id;
    let fx = h.state_mut().session.execute("effect.apply", json!({"layers": [id.0], "effect": "ec.blur.gaussian"})).unwrap()["effects"][0].as_u64().unwrap();
    h.state_mut().show_panel(effectcraft_ui_egui::dock::PanelKind::EffectControls);
    h.run_steps(3);
    let at = rect(&h, &format!("edit.clip.{}.video", id.0)).center();
    click(&mut h, at);
    h.state_mut().session.state.selected_props = vec![(id, fx)];
    h.run_steps(3);
    assert!(h.state().auto.find(&format!("effectControls.effect.{fx}.name")).is_some(), "Effect Controls shows the effect");
    key(&mut h, Key::Enter, Modifiers::NONE);
    let opened = h.ctx.data(|d| d.get_temp::<String>(egui::Id::unique(("ec-rename", fx))));
    assert_eq!(opened.as_deref(), Some("Gaussian Blur"), "the Effect Controls field opens");
    h.event(Event::Text("Soft".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    let clip = h.state().session.active_comp().unwrap().layer(id).unwrap().name.clone();
    assert_eq!(clip, "A", "the clip keeps its name");
}

/// A double-click on a track's name opens its field; Enter commits it as
/// `tracks.set` (one undo step) and Escape leaves the name alone.
#[test]
fn enter_commits_a_track_rename_and_escape_cancels() {
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    let label = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find("edit.track.v.0.name").map(|e| e.label.clone()).unwrap_or_default();
    let old = label(&h);
    assert!(!old.is_empty());
    let steps = undo_len(&h);
    let at = rect(&h, "edit.track.v.0.name").center();
    double_click_at(&mut h, at);
    h.event(Event::Text("Titles".into()));
    h.step();
    key(&mut h, Key::Escape, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!((label(&h), undo_len(&h)), (old.clone(), steps), "Escape leaves it");
    let at = rect(&h, "edit.track.v.0.name").center();
    double_click_at(&mut h, at);
    h.event(Event::Text("Titles".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.run_steps(3);
    assert!(label(&h).ends_with("Titles"), "{}", label(&h));
    assert_eq!(undo_len(&h), steps + 1, "one undo step");
}

/// A click or a double-click inside the open track-name field edits there:
/// the header's menu area (registered over the name) took the press, so the field lost its focus
/// and committed half a rename, and a double-click reopened the field with the old name.
#[test]
fn clicks_inside_an_open_track_name_field_keep_editing() {
    let _turn = crate::common::turn();
    let (mut h, _, _) = harness();
    let label = |h: &Harness<'_, EffectcraftApp>| h.state().auto.find("edit.track.v.0.name").map(|e| e.label.clone()).unwrap_or_default();
    let steps = undo_len(&h);
    let at = rect(&h, "edit.track.v.0.name").center();
    double_click_at(&mut h, at);
    h.event(Event::Text("Ti".into()));
    h.step();
    click(&mut h, at);
    h.run_steps(2);
    assert_eq!(undo_len(&h), steps, "a click inside the field commits nothing");
    double_click_at(&mut h, at);
    h.run_steps(2);
    assert_eq!(undo_len(&h), steps, "nor does a double-click");
    h.event(Event::Key { key: Key::End, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::Text("tles".into()));
    h.step();
    key(&mut h, Key::Enter, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!(undo_len(&h), steps + 1, "one rename");
    assert!(label(&h).ends_with("tles") && label(&h).contains("Ti"), "{}", label(&h));
}

/// A click on the level line inside a sound fade never puts a volume point inside the fade.
#[test]
fn a_volume_point_never_goes_inside_a_sound_fade() {
    use effectcraft_project::{Footage, FootageKind, LayerId};
    use effectcraft_time::{FrameRate, Tick};
    use std::sync::Arc;
    struct Wav;
    impl effectcraft_engine::Importer for Wav {
        fn probe(&self, _: &str) -> std::result::Result<Footage, String> {
            Ok(Footage {
                path: "voice.wav".into(),
                kind: FootageKind::Audio,
                width: 0,
                height: 0,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(12.0),
                has_video: false,
                has_audio: true,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let _turn = crate::common::turn();
    let mut s = Session { importer: Some(Arc::new(Wav)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 20})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    let layer = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 1.0, "out": 9.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("clip.fade", json!({"layers": [layer], "edge": "in", "length": 2.0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    let points = |h: &Harness<'_, EffectcraftApp>| -> Vec<f64> {
        let l = h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().clone();
        let baked = l.clip.as_ref().map(|c| c.baked.clone()).unwrap_or_default();
        l.props.prop("audio/levels").unwrap().keys.iter().filter(|k| !baked.iter().any(|b| b.is("audio/levels", k))).map(|k| k.time.seconds()).collect()
    };
    let fade_end = 2.0 + 1.0 / 30.0;
    let line = rect(&h, &format!("edit.clip.{layer}.level"));
    click(&mut h, pos2(line.min.x + line.width() * 0.125, line.center().y));
    let p = points(&h);
    assert!(p.len() == 1 && (p[0] - fade_end).abs() < 1e-3, "a point just after the fade: {p:?}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(60);
    assert!(points(&h).is_empty());
    let line = rect(&h, &format!("edit.clip.{layer}.level"));
    click(&mut h, pos2(line.min.x + line.width() * 0.625, line.center().y));
    h.run_steps(60);
    let p0 = rect(&h, &format!("edit.clip.{layer}.level.0"));
    drag(&mut h, p0.center(), pos2(line.min.x + line.width() * 0.0625, p0.center().y), Modifiers::NONE);
    let p = points(&h);
    assert!(p.len() == 1 && (p[0] - fade_end).abs() < 1e-3, "stopped after the fade: {p:?}");
}

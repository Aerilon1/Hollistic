//! The Edit timeline's polish: the live drag readout and snap guide, the hover and
//! selection readouts, clip bar states, shortcut hints in the menus, the playhead's head, the
//! toolbar that fits and the drop ghost. These draw the viewer, so they take turns (`render_turn`).

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::NodeT as _;
use serde_json::json;

fn render_turn() -> std::sync::MutexGuard<'static, ()> {
    crate::common::turn()
}

const FPS: f64 = 30.0;

struct Ids {
    /// The Project panel's precomp "B" (4 s; "A" is on the timeline).
    item_b: u64,
    /// "A" on V1 at 0 s and on V2 at 6 s.
    clip_a: u64,
    clip_b: u64,
}

/// Master sequence (30 s) in a window `width` wide.
fn harness(width: f32) -> (Harness<'static, EffectcraftApp>, Ids) {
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
    let mut h = Harness::builder().with_size(vec2(width, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, Ids { item_b, clip_a, clip_b })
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

fn pps(h: &Harness<'_, EffectcraftApp>) -> f64 {
    h.state().auto.find("edit.ruler").unwrap().label.split_once(',').map(|(_, b)| b.parse::<f64>().unwrap()).unwrap()
}

/// Press at `from` and move to `to` in steps, leaving the button down.
fn press_and_move(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, modifiers: Modifiers) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::ModifiersChanged(modifiers));
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.run_steps(2);
}

fn release(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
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
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn clip_video(h: &Harness<'_, EffectcraftApp>, layer: u64) -> Rect {
    rect(h, &format!("edit.clip.{layer}.video"))
}

/// Item 1: trimming an out edge shows the new In / Out / Duration and the frames it moved next to
/// the pointer, and the readout goes when the button does.
#[test]
fn trimming_an_edge_reads_out_the_new_span() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    assert!(h.state().auto.find("edit.dragReadout").is_none(), "no readout before a drag");
    let r = clip_video(&h, ids.clip_a);
    let edge = pos2(r.max.x - 2.0, r.center().y + 6.0);
    // Shift: no snapping, so the edge lands on 2.5 s (frame 75) exactly.
    let to = edge - vec2(x_of(&h, 4.0) - x_of(&h, 2.5), 0.0);
    press_and_move(&mut h, edge, to, Modifiers::SHIFT);
    let (_, text) = find(&h, "edit.dragReadout").expect("a readout while the edge drags");
    assert!(text.contains("Dur 0:00:02:15") && text.contains("Out 0:00:02:15") && text.contains("In 0:00:00:00"), "{text}");
    assert!(text.contains("(-45 f)"), "the frames the edge moved: {text}");
    release(&mut h, to);
    assert!(h.state().auto.find("edit.dragReadout").is_none(), "the readout goes with the button");
}

/// Item 1: a slip reads out its offset in frames.
#[test]
fn slipping_reads_out_its_offset() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    // A slip needs source to slip into: shorten the clip first.
    h.state_mut().session.execute("clip.trim", json!({"layers": [ids.clip_a], "edge": "out", "delta": -2.0})).unwrap();
    h.run_steps(2);
    let r = clip_video(&h, ids.clip_a);
    let from = r.center();
    let to = from + vec2(x_of(&h, 0.5) - x_of(&h, 0.0), 0.0);
    press_and_move(&mut h, from, to, Modifiers::ALT);
    let (_, text) = find(&h, "edit.dragReadout").expect("a readout while the clip slips");
    assert!(text.starts_with("Slip "), "{text}");
    release(&mut h, from);
}

/// Item 2: a drag that snaps to a clip's edge draws the guide through the lanes at that time,
/// until the drag ends.
#[test]
fn a_snapping_drag_draws_a_guide_at_the_edge() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    assert!(h.state().auto.find("edit.snapGuide").is_none());
    // Clip B starts at 6 s on V2: drop its start 3 px past the end of clip A (4 s).
    let r = clip_video(&h, ids.clip_b);
    let from = r.center();
    let to = from + vec2(x_of(&h, 4.0) - x_of(&h, 6.0) + 3.0, 0.0);
    press_and_move(&mut h, from, to, Modifiers::NONE);
    let (g, _) = find(&h, "edit.snapGuide").expect("the guide while the drag is snapped");
    assert!((g.center().x - x_of(&h, 4.0)).abs() <= 1.0, "at 4 s: {g:?} vs {}", x_of(&h, 4.0));
    assert!(g.width() <= 1.5 && g.height() > 100.0, "a thin line through the lanes: {g:?}");
    release(&mut h, to);
    assert!(h.state().auto.find("edit.snapGuide").is_none(), "gone with the drag");
    // Held with Shift (no snapping) it is never drawn.
    let r = clip_video(&h, ids.clip_a);
    let from = r.center();
    let to = from + vec2(x_of(&h, 9.0) - x_of(&h, 0.0) - 3.0, 0.0);
    press_and_move(&mut h, from, to, Modifiers::SHIFT);
    assert!(h.state().auto.find("edit.snapGuide").is_none(), "Shift suspends snapping");
    release(&mut h, to);
}

/// Item 3: the clip under the pointer registers its hover state; it goes when the pointer does.
#[test]
fn hovering_a_clip_registers_its_hover() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    let id = format!("edit.clip.{}.hover", ids.clip_a);
    assert!(h.state().auto.find(&id).is_none());
    let at = clip_video(&h, ids.clip_a).center();
    h.event(Event::PointerMoved(at));
    h.run_steps(3);
    assert!(h.state().auto.find(&id).is_some(), "hovered");
    assert!(h.state().auto.find(&format!("edit.clip.{}.hover", ids.clip_b)).is_none(), "only the clip under the pointer");
    // Over empty track space after the clips.
    h.event(Event::PointerMoved(pos2(x_of(&h, 20.0), at.y)));
    h.run_steps(4);
    assert!(h.state().auto.find(&id).is_none(), "not hovered any more");
}

/// Item 4: the selection readout spans the selected clips; nothing selected reads empty.
#[test]
fn the_selection_readout_spans_both_selected_clips() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    assert_eq!(find(&h, "edit.selection").expect("registered").1, "", "nothing selected");
    h.state_mut().session.execute("layer.select", json!({"layers": [ids.clip_a, ids.clip_b]})).unwrap();
    h.run_steps(3);
    assert_eq!(find(&h, "edit.selection").unwrap().1, "In 0:00:00:00 · Out 0:00:10:00 · Dur 0:00:10:00");
    h.state_mut().session.execute("layer.select", json!({"layers": [ids.clip_b]})).unwrap();
    h.run_steps(3);
    assert_eq!(find(&h, "edit.selection").unwrap().1, "In 0:00:06:00 · Out 0:00:10:00 · Dur 0:00:04:00");
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.run_steps(3);
    assert_eq!(find(&h, "edit.selection").unwrap().1, "");
}

/// Item 5: a locked clip's bar has no lock emoji anywhere in its label, and a hidden or muted one
/// says so.
#[test]
fn locked_and_hidden_bars_say_so_without_an_emoji() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    h.state_mut().session.execute("layer.setSwitch", json!({"layers": [ids.clip_a], "switch": "lock", "value": true})).unwrap();
    h.state_mut().session.execute("clip.enable", json!({"layers": [ids.clip_b], "on": false})).unwrap();
    h.run_steps(3);
    let a = find(&h, &format!("edit.clip.{}.video", ids.clip_a)).unwrap().1;
    assert!(a.contains("locked") && !a.contains('🔒'), "{a}");
    let b = find(&h, &format!("edit.clip.{}.video", ids.clip_b)).unwrap().1;
    assert!(b.contains("hidden"), "{b}");
    assert!(!find(&h, &format!("edit.clip.{}.video", ids.clip_a)).unwrap().1.contains("hidden"));
}

/// Item 6: the clip menu's rows carry the key the menu bar shows for the command Edit view
/// reroutes to them.
#[test]
fn the_clip_menu_shows_shortcut_hints() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    // The Edit Timeline scope's key (S), not the menu bar's Split Layer key.
    let want = effectcraft_ui_egui::menus::shortcut_text("S");
    let at = clip_video(&h, ids.clip_a).center();
    right_click(&mut h, at);
    let row = egui_kittest::kittest::Queryable::query_by_label_contains(&h, "Split at Playhead").expect("the Split row");
    let label = row.accesskit_node().label().unwrap_or_default();
    assert!(label.ends_with(&want), "the row reads `{label}`, the scope's key is {want}");
}

/// Item 7: the playhead's head is registered at its time.
#[test]
fn the_playhead_registers_edit_cti_at_its_time() {
    let _turn = render_turn();
    let (mut h, _) = harness(1600.0);
    h.state_mut().session.execute("time.set", json!({"time": 2.0})).unwrap();
    h.run_steps(3);
    let (r, _) = find(&h, "edit.cti").expect("the playhead's head");
    assert!((r.center().x - x_of(&h, 2.0)).abs() <= 0.5, "{r:?} vs {}", x_of(&h, 2.0));
    assert!((r.width() - 12.0).abs() < 0.1 && (r.height() - 20.0).abs() < 0.1, "the Layer view's size: {r:?}");
}

/// Item 8: at a narrow width every toolbar control is inside the panel or in the "…" menu, which
/// lists what moved there and works; at a wide one nothing (but the last entries) is in it.
#[test]
fn the_toolbar_fits_a_narrow_panel_and_a_wide_one() {
    let _turn = render_turn();
    // (710 px leaves the Timeline the 600 px it had at 900 in the old Default layout,
    // beside the Editing workspace's Audio column.)
    let (mut h, _) = harness(710.0);
    let area = rect(&h, "edit.timeline.area");
    let (_, hidden) = find(&h, "edit.toolbar.overflow").expect("the … button in a narrow Timeline");
    let hidden: Vec<&str> = hidden.split(',').collect();
    assert!(hidden.len() >= 3 && hidden.contains(&"fit"), "the tail moved: {hidden:?}");
    for e in h.state().auto.query("edit.toolbar.") {
        let id = e.id.trim_start_matches("edit.toolbar.");
        assert!(e.rect[0] + e.rect[2] <= area.max.x + 0.5 && e.rect[0] >= area.min.x - 0.5, "{id} is inside the panel: {:?} / {area:?}", e.rect);
        assert!(!hidden.contains(&id), "{id} is in the menu, not in the bar");
    }
    for id in ["export", "settings"] {
        assert!(h.state().auto.find(&format!("edit.toolbar.{id}")).is_some(), "{id} stays in the bar");
    }
    // The menu: its rows are registered while it is open, and one runs. (without the
    // Edit | Layers switch Marker fits in the bar at this width; Fit is still in the menu.)
    assert!(h.state().auto.find("edit.toolbar.overflow.fit").is_none(), "closed");
    h.state_mut().ui.timeline.pps = Some(500.0);
    h.run_steps(2);
    let btn = rect(&h, "edit.toolbar.overflow").center();
    click(&mut h, btn);
    let row = rect(&h, "edit.toolbar.overflow.fit").center();
    click(&mut h, row);
    assert_eq!(h.state().ui.timeline.pps, None, "Fit runs from the menu");

    let (h, _) = harness(1600.0);
    // Only its Zoom to Selection and tool buttons (the last entries) may be in the menu.
    if let Some((_, hidden)) = find(&h, "edit.toolbar.overflow") {
        // And Opacity Lines, after them.
        assert!(
            // And the edit-point buttons before them.
            // And the Version button before those; and the Rolling Edit tool.
            hidden.split(',').all(|id| {
                [
                    "recordVoice",
                    "recordScreen", // Hollistic
                    "cleanUpVoice",
                    "splitScenes",
                    "version",
                    "prevEdit",
                    "nextEdit",
                    "tool.select",
                    "tool.razor",
                    "tool.roll",
                    "tool.trackForward",
                    "adjustment",
                    // Hollistic: always in the menu.
                    "addVideo",
                    "addAudio",
                    "ripple.track",
                    "ripple.all",
                ]
                .contains(&id)
            }),
            "at 1600 px only the newest entries move: {hidden}"
        );
    }
    for id in ["fit", "captions", "removeSilence", "title", "marker"] {
        assert!(h.state().auto.find(&format!("edit.toolbar.{id}")).is_some(), "{id} is in the bar");
    }
}

/// Mid-drag of the Project panel's item `item` over (`time`, track `row_id`): the harness left with
/// the button down.
fn drag_item_over(h: &mut Harness<'_, EffectcraftApp>, item: u64, time: f64, row_id: &str) -> Pos2 {
    let from = rect(h, &format!("project.item.{item}.name")).center();
    let to = pos2(x_of(h, time), rect(h, row_id).center().y);
    press_and_move(h, from, to, Modifiers::NONE);
    to
}

/// Item 9: the drop ghost is as wide as the item lasts at this zoom, on an open track and on a
/// locked one (which tints it and says so in its id).
#[test]
fn the_drop_ghost_spans_the_items_real_length() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0);
    let to = drag_item_over(&mut h, ids.item_b, 12.0, "edit.track.v.0");
    let (g, _) = find(&h, "edit.dropGhost").expect("a ghost while the item is over a track");
    let want = (4.0 * pps(&h)) as f32;
    assert!((g.width() - want).abs() <= 1.5, "a 4 s item at {} px/s is {want} px wide: {g:?}", pps(&h));
    assert!((g.min.x - x_of(&h, 12.0)).abs() <= 1.5, "from the drop time: {g:?}");
    assert!(h.state().auto.find("edit.dropGhost.locked").is_none());
    release(&mut h, to);
    // Over the locked V2.
    h.state_mut().session.execute("tracks.set", json!({"index": 1, "locked": true})).unwrap();
    h.run_steps(3);
    let to = drag_item_over(&mut h, ids.item_b, 12.0, "edit.track.v.1");
    let (g, _) = find(&h, "edit.dropGhost.locked").expect("the ghost over a locked track says so");
    assert!((g.width() - want).abs() <= 1.5, "{g:?}");
    release(&mut h, to);
}

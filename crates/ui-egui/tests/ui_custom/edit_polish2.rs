//! The Edit timeline's polish, second part: transitions you can see and drag, track
//! headers that stay readable and resize, Zoom to Selection / Alt+wheel / autoscroll, and the Razor
//! tool. These draw the viewer, so they take turns (`render_turn`); run them with `--test-threads=1`.

use effectcraft_engine::Session;
use effectcraft_engine::project::edit_sequence::TrackHeight;
use effectcraft_engine::time::Tick;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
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

/// Master sequence (30 s) in a window `width` wide; `extra_audio` more audio tracks at the bottom.
fn harness(width: f32, extra_audio: usize) -> (Harness<'static, EffectcraftApp>, Ids) {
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
    for _ in 0..extra_audio {
        s.execute("tracks.add", json!({"audio": true})).unwrap();
    }
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = Harness::builder().with_size(vec2(width, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, Ids { clip_a, clip_b, item_b })
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<(Rect, String)> {
    h.state().auto.find(id).map(|e| (Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])), e.label.clone()))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}")).0
}

fn ruler(h: &Harness<'_, EffectcraftApp>) -> (f32, f64, f64) {
    let e = h.state().auto.find("edit.ruler").unwrap().clone();
    let (start, pps) = e.label.split_once(',').map(|(a, b)| (a.parse::<f64>().unwrap(), b.parse::<f64>().unwrap())).unwrap();
    (e.rect[0], start, pps)
}

/// Screen x of comp time `t`.
fn x_of(h: &Harness<'_, EffectcraftApp>, t: f64) -> f32 {
    let (x0, start, pps) = ruler(h);
    x0 + 6.0 + ((t - start) * pps) as f32
}

fn pps(h: &Harness<'_, EffectcraftApp>) -> f64 {
    ruler(h).2
}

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

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    click_with(h, at, Modifiers::NONE);
}

/// Click toolbar entry `id` (`edit.toolbar.<id>`), in the bar or, when the panel is too narrow for
/// it, in the "…" menu.
fn click_toolbar(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    if let Some((r, _)) = find(h, &format!("edit.toolbar.{id}")) {
        click(h, r.center());
        return;
    }
    let more = rect(h, "edit.toolbar.overflow").center();
    click(h, more);
    let row = rect(h, &format!("edit.toolbar.overflow.{id}")).center();
    click(h, row);
}

fn undo_steps(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

fn span(h: &Harness<'_, EffectcraftApp>, layer: u64) -> (Tick, Tick) {
    let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(layer)).unwrap().clone();
    (l.in_point, l.out_point)
}

fn tick(frames: i64) -> Tick {
    effectcraft_engine::time::FrameRate::FPS_30.tick_of(frames)
}

/// Clip C ("B", 4 s) after "A" on V1 at 3 s with a 1 s dissolve into it: A 0..4, C 3..7. The
/// timeline is zoomed to 150 px/s so a frame is 5 px.
fn with_transition() -> (Harness<'static, EffectcraftApp>, Ids, u64) {
    let (mut h, ids) = harness(1600.0, 0);
    let s = &mut h.state_mut().session;
    let c = s.execute("clip.add", json!({"item": ids.item_b, "lane": 0, "time": 4})).unwrap()["layer"].as_u64().unwrap();
    // The clips have no handles: the transition (and its drags) move C, as before.
    s.execute("sequence.settings", json!({"ripple": "track"})).unwrap();
    s.execute("clip.transition", json!({"layer": c, "length": 1.0})).unwrap();
    h.state_mut().ui.timeline.pps = Some(150.0);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(4);
    (h, ids, c)
}

fn overlap(h: &Harness<'_, EffectcraftApp>, a: u64, c: u64) -> Tick {
    span(h, a).1 - span(h, c).0
}

/// Item 1: the transition is an object: it has a hover text with kind, length and curve.
#[test]
fn a_transition_names_itself_when_hovered() {
    let _turn = render_turn();
    let (mut h, ids, c) = with_transition();
    let (r, text) = find(&h, &format!("edit.transition.{c}")).expect("the transition's area");
    assert!(text.starts_with("Dissolve · 0:00:01:00 · "), "kind, length, curve: {text}");
    assert!((r.min.x - x_of(&h, 3.0)).abs() <= 1.0 && (r.max.x - x_of(&h, 4.0)).abs() <= 1.0, "over the overlap, 3 s to 4 s: {r:?}");
    h.event(Event::PointerMoved(r.center()));
    h.run_steps(3);
    assert!(find(&h, &format!("edit.clip.{c}.hover")).is_some(), "the clip under the pointer is hovered");
    assert!(find(&h, &format!("edit.transition.{}", ids.clip_a)).is_none(), "only the clip that has one");
}

/// Item 1: dragging the transition 6 frames wider (the pointer moves left, the clip's in point with
/// it) lengthens the overlap by 6 frames, in one undo step, and reads out what it did.
#[test]
fn dragging_a_transition_six_frames_wider_is_one_undo_step() {
    let _turn = render_turn();
    let (mut h, ids, c) = with_transition();
    assert_eq!(overlap(&h, ids.clip_a, c), tick(30));
    let from = rect(&h, &format!("edit.transition.{c}")).center();
    let steps = undo_steps(&h);
    let to = from - vec2(6.0 * (pps(&h) / FPS) as f32, 0.0);
    press_and_move(&mut h, from, to, Modifiers::NONE);
    let (_, text) = find(&h, "edit.dragReadout").expect("a readout while the transition drags");
    assert!(text.starts_with("Transition 36 f (+6 f)"), "{text}");
    release(&mut h, to);
    assert_eq!(overlap(&h, ids.clip_a, c), tick(36), "6 frames wider");
    assert_eq!(undo_steps(&h), steps + 1, "one undo step for the whole drag");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(overlap(&h, ids.clip_a, c), tick(30), "undo puts the length back");
}

/// Item 1: a drag past what the clips allow stops at the limit (half of a clip, 2 s here) and the
/// readout says so.
#[test]
fn a_transition_drag_past_the_limit_stops_there() {
    let _turn = render_turn();
    let (mut h, ids, c) = with_transition();
    let from = rect(&h, &format!("edit.transition.{c}")).center();
    let to = from - vec2(2.5 * pps(&h) as f32, 0.0);
    press_and_move(&mut h, from, to, Modifiers::NONE);
    let (_, text) = find(&h, "edit.dragReadout").expect("a readout");
    assert!(text.contains("60 f") && text.contains("the longest"), "{text}");
    release(&mut h, to);
    assert_eq!(overlap(&h, ids.clip_a, c), tick(60), "stopped at half of a 4 s clip");
}

/// Item 2: a long track name does not run under the switches, and the switches stand in the same
/// columns on every track; the clip count shows at Normal height.
#[test]
fn track_headers_keep_the_name_clear_of_the_switches_and_count_clips() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0, 0);
    h.state_mut().session.execute("tracks.set", json!({"audio": false, "index": 0, "name": "A very long track name that cannot possibly fit here"})).unwrap();
    h.state_mut().session.execute("tracks.set", json!({"audio": true, "index": 0, "name": "Another long name for the first sound track"})).unwrap();
    h.run_steps(3);
    for kind in ["v", "a"] {
        let name = rect(&h, &format!("edit.track.{kind}.0.name"));
        for switch in ["locked", "off"] {
            let sw = rect(&h, &format!("edit.track.{kind}.0.{switch}"));
            assert!(!name.intersects(sw), "{kind} name {name:?} and {switch} {sw:?} are disjoint");
        }
        let header = rect(&h, &format!("edit.track.{kind}.0"));
        assert!(name.min.x >= header.min.x && name.max.x <= header.max.x, "the name stays in its header");
    }
    for switch in ["locked", "off"] {
        let (v, a) = (rect(&h, &format!("edit.track.v.0.{switch}")), rect(&h, &format!("edit.track.a.0.{switch}")));
        assert_eq!(v.min.x, a.min.x, "{switch} is in the same column on video and audio tracks");
    }
    assert_eq!(find(&h, "edit.track.v.0.count").expect("a clip count").1, "1 clip");
    assert_eq!(find(&h, "edit.track.v.1.count").unwrap().1, "1 clip");
    h.state_mut().session.execute("clip.add", json!({"item": ids.item_b, "lane": 0, "time": 10})).unwrap();
    h.run_steps(3);
    assert_eq!(find(&h, "edit.track.v.0.count").unwrap().1, "2 clips");
    // A small track has no room for it.
    h.state_mut().session.execute("tracks.set", json!({"audio": false, "index": 0, "height": "small"})).unwrap();
    h.run_steps(3);
    assert!(find(&h, "edit.track.v.0.count").is_none(), "no count on a Small track");
}

/// Item 2: dragging a header's bottom edge 30 px down makes the track Large, in one undo step.
#[test]
fn dragging_a_track_headers_bottom_edge_resizes_the_track_in_one_undo_step() {
    let _turn = render_turn();
    let (mut h, _) = harness(1600.0, 0);
    let height = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().edit.as_ref().unwrap().video_tracks[0].height;
    assert_eq!(height(&h), TrackHeight::Normal);
    let grip = rect(&h, "edit.track.v.0.resize");
    let from = pos2(grip.min.x + 30.0, grip.center().y);
    let steps = undo_steps(&h);
    press_and_move(&mut h, from, from + vec2(0.0, 30.0), Modifiers::NONE);
    release(&mut h, from + vec2(0.0, 30.0));
    assert_eq!(height(&h), TrackHeight::Large, "44 px + 30 px is nearest Large");
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(height(&h), TrackHeight::Normal);
}

/// Item 3: Zoom to Selection (the command agents and the menu run) fits the selected clip's 2 s in
/// the lanes, and the whole sequence again with nothing selected.
#[test]
fn zoom_to_selection_fits_the_selected_clips() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0, 0);
    h.state_mut().session.execute("clip.trim", json!({"layers": [ids.clip_b], "edge": "out", "delta": -2.0})).unwrap();
    h.state_mut().session.execute("layer.select", json!({"layers": [ids.clip_b]})).unwrap();
    h.state_mut().session.execute("timeline.zoomToSelection", json!({})).unwrap();
    h.run_steps(4);
    let area = rect(&h, "edit.timeline.area");
    // The lanes show from 6 px in to the scroll bar (10 px).
    let visible = (area.max.x - 10.0) - (area.min.x + 6.0);
    let shown = x_of(&h, 8.0) - x_of(&h, 6.0);
    assert!(shown / visible > 0.93 && shown / visible <= 1.0, "the 2 s fill the lanes ±5 %: {shown} of {visible}");
    assert!(x_of(&h, 6.0) >= area.min.x && x_of(&h, 8.0) <= area.max.x, "both ends in view");
    h.state_mut().session.execute("layer.select", json!({"layers": []})).unwrap();
    h.state_mut().session.execute("timeline.zoomToSelection", json!({})).unwrap();
    h.run_steps(4);
    let all = x_of(&h, 30.0) - x_of(&h, 0.0);
    assert!(all <= visible + 1.0 && all > visible * 0.9, "the whole 30 s again: {all} of {visible}");
    // Hollistic: no toolbar button (Fit is there); the command stays.
    assert!(find(&h, "edit.toolbar.zoomSel").is_none());
}

/// Item 3: Alt+wheel zooms like Ctrl+wheel.
#[test]
fn alt_wheel_zooms_the_time_axis() {
    let _turn = render_turn();
    let (mut h, _) = harness(1600.0, 0);
    let before = pps(&h);
    h.event(Event::PointerMoved(rect(&h, "edit.timeline.area").center()));
    h.event(Event::ModifiersChanged(Modifiers::ALT));
    h.step();
    h.event(Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, 4.0),
        phase: egui::TouchPhase::Move,
        modifiers: Modifiers::ALT,
        source: egui::MouseWheelSource::Wheel,
    });
    h.run_steps(8);
    assert!(pps(&h) > before * 1.2, "zoomed in: {before} -> {}", pps(&h));
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
}

/// Item 3: a clip dragged and held near the bottom edge of the lanes scrolls the tracks up.
#[test]
fn a_drag_held_near_the_bottom_edge_scrolls_the_tracks() {
    let _turn = render_turn();
    // Plenty of audio tracks: the tracks overflow the panel.
    let (mut h, ids) = harness(1600.0, 14);
    let area = rect(&h, "edit.timeline.area");
    // The first sound track's header: it stays in view while the tracks scroll a little.
    let top_before = rect(&h, "edit.track.a.0").min.y;
    let from = rect(&h, &format!("edit.clip.{}.video", ids.clip_a)).center();
    let to = pos2(from.x, area.max.y - 10.0);
    press_and_move(&mut h, from, to, Modifiers::NONE);
    h.run_steps(8);
    // The autoscroll is fast (1200 px/s at the deepest): after this many frames the first sound
    // track is usually scrolled out of the lanes, and the registry holds drawn tracks only.
    let scrolled = find(&h, "edit.track.a.0").is_none_or(|(r, _)| top_before - r.min.y > 10.0);
    assert!(scrolled, "the tracks scrolled up while the pointer was held (first sound track was at {top_before})");
    release(&mut h, to);
}

/// Item 4: with the Razor tool a click on a clip splits it at the pointer's time (a whole frame),
/// in one undo step, and the clip does not move when dragged.
#[test]
fn a_razor_click_splits_the_clip_at_the_pointer() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0, 0);
    // Reachable in the bar, or in its "..." menu when the panel is too narrow for it.
    assert!(find(&h, "edit.tool.razor").is_some() || find(&h, "edit.toolbar.overflow").is_some());
    click_toolbar(&mut h, "tool.razor");
    // (The menu closes on the click, so the entry is not listed any more: the guide below shows the tool is on.)
    let r = rect(&h, &format!("edit.clip.{}.video", ids.clip_a));
    // A drag with the Razor moves nothing.
    press_and_move(&mut h, r.center(), r.center() + vec2(60.0, 0.0), Modifiers::NONE);
    release(&mut h, r.center() + vec2(60.0, 0.0));
    assert_eq!(span(&h, ids.clip_a), (tick(0), tick(120)), "not moved");
    // The guide follows the pointer over the lanes.
    h.event(Event::PointerMoved(pos2(x_of(&h, 2.5), r.center().y)));
    h.run_steps(3);
    assert!(find(&h, "edit.razor.guide").is_some(), "a cut line under the pointer");
    let layers = h.state().session.active_comp().unwrap().layers.len();
    let steps = undo_steps(&h);
    let at = pos2(x_of(&h, 2.5), r.center().y);
    click(&mut h, at);
    let comp = h.state().session.active_comp().unwrap();
    assert_eq!(comp.layers.len(), layers + 1, "split in two");
    assert_eq!(span(&h, ids.clip_a).1, tick(75), "the first part ends at 2.5 s (frame 75)");
    assert!(comp.layers.iter().any(|l| l.in_point == tick(75) && l.out_point == tick(120)), "the second part runs 2.5 s to 4 s");
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
}

/// Item 4: Shift-click with the Razor cuts the clips on every track at that time.
#[test]
fn a_shift_razor_click_splits_every_track() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0, 0);
    // A second clip on V2 over the same time (1 s to 5 s), under A (0 s to 4 s).
    h.state_mut().session.execute("clip.add", json!({"item": ids.item_b, "lane": 1, "time": 1})).unwrap();
    h.run_steps(3);
    h.state_mut().session.execute("timeline.editTool", json!({"tool": "razor"})).unwrap();
    h.run_steps(2);
    let layers = h.state().session.active_comp().unwrap().layers.len();
    let at = pos2(x_of(&h, 2.5), rect(&h, &format!("edit.clip.{}.video", ids.clip_a)).center().y);
    let steps = undo_steps(&h);
    click_with(&mut h, at, Modifiers::SHIFT);
    let comp = h.state().session.active_comp().unwrap();
    assert_eq!(comp.layers.len(), layers + 2, "both clips at 2.5 s are split");
    assert_eq!(comp.layers.iter().filter(|l| l.in_point == tick(75)).count(), 2);
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
}

/// Item 4: the tool goes back to Select when the sequence leaves the Edit view.
#[test]
fn leaving_the_edit_view_resets_the_tool_to_select() {
    let _turn = render_turn();
    let (mut h, ids) = harness(1600.0, 0);
    h.state_mut().session.execute("timeline.editTool", json!({"tool": "razor"})).unwrap();
    h.run_steps(2);
    let at = pos2(x_of(&h, 2.0), rect(&h, &format!("edit.clip.{}.video", ids.clip_a)).center().y);
    h.event(Event::PointerMoved(at));
    h.run_steps(3);
    assert!(find(&h, "edit.razor.guide").is_some(), "the Razor is on");
    // A plain composition for a moment, then back.
    h.state_mut().session.execute("sequence.convert", json!({"on": false})).unwrap();
    h.run_steps(4);
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(4);
    h.event(Event::PointerMoved(at + vec2(3.0, 0.0)));
    h.run_steps(3);
    assert!(find(&h, "edit.razor.guide").is_none(), "back to Select");
    // A click now selects.
    let layers = h.state().session.active_comp().unwrap().layers.len();
    click(&mut h, at);
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), layers, "no split with Select");
    assert!(h.state().session.state.selected_layers.iter().any(|l| l.0 == ids.clip_a), "it selected the clip");
}

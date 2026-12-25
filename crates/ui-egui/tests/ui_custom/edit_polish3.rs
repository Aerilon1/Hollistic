//! The Edit timeline's polish, third part: marker comments, the Colour menu and the
//! markers' automation ids, the divider between the video and audio sections, and Ctrl-drag scrub
//! audio on the ruler. These draw the viewer, so they take turns (`render_turn`); run them with
//! `--test-threads=1`.

use std::sync::{Arc, Mutex};

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::audio::{AudioDevice, AudioFeed};
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

fn render_turn() -> std::sync::MutexGuard<'static, ()> {
    crate::common::turn()
}

const FPS: f64 = 30.0;

/// An output that records the feed it is given.
#[derive(Clone, Default)]
struct Fake(Arc<Mutex<Option<Arc<AudioFeed>>>>);

impl AudioDevice for Fake {
    fn sample_rate(&self) -> u32 {
        48000
    }
    fn start(&mut self, feed: Arc<AudioFeed>) -> Result<(), String> {
        *self.0.lock().unwrap() = Some(feed);
        Ok(())
    }
    fn stop(&mut self) {}
}

struct Ids {
    /// "A" (4 s) on V1 at 0 s.
    clip_a: u64,
}

/// Master sequence (30 s, 1600 px wide) with clip A on V1; `audible` adds a layer that sounds a
/// tone and an audio output that is `fake`.
fn harness(audible: Option<&Fake>) -> (Harness<'static, EffectcraftApp>, Ids) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let item_a = s.execute("comp.new", json!({"name": "A", "width": 160, "height": 90, "frameRate": FPS, "duration": 4, "open": false})).unwrap()["comp"]
        .as_u64()
        .unwrap();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    let clip_a = s.execute("clip.add", json!({"item": item_a, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    if audible.is_some() {
        let l = s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
        s.execute("effect.apply", json!({"layers": [l], "effect": "ec.audio.tone"})).unwrap();
        s.execute("layer.setSwitch", json!({"layers": [l], "switch": "audio", "value": true})).unwrap();
    }
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut app = EffectcraftApp::new(s);
    if let Some(f) = audible {
        let f = f.clone();
        app.hooks.audio_device = Some(Box::new(move |_| Some(Box::new(f.clone()) as Box<dyn AudioDevice>)));
    }
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(4);
    (h, Ids { clip_a })
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<(Rect, String)> {
    h.state().auto.find(id).map(|e| (Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])), e.label.clone()))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}")).0
}

/// (ruler's left x, scroll start, pixels per second).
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

fn zoom(h: &mut Harness<'_, EffectcraftApp>, pps: f64) {
    h.state_mut().ui.timeline.pps = Some(pps);
    h.state_mut().ui.timeline.start = 0.0;
    h.run_steps(4);
}

fn press_and_move(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2, modifiers: Modifiers) {
    h.event(Event::ModifiersChanged(modifiers));
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers });
    h.step();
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

/// Two quick clicks in one frame: a double-click. The events go straight into the frame's input:
/// the harness's queued events each get a frame of their own, 0.25 s apart, past egui's 0.3 s
/// double-click delay.
fn double_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false, true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    }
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

fn menu_row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    egui_kittest::kittest::Queryable::query_by_label(h, label)
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        menu_row(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn close_menu(h: &mut Harness<'_, EffectcraftApp>) {
    h.event(Event::Key { key: Key::Escape, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn undo_steps(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

fn wait_for(done: impl Fn() -> bool) {
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !done() && std::time::Instant::now() < until {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// Item 1: at 4 s per 100 px a marker shows its comment beside its tab (`edit.marker.<index>` covers
/// both); a marker too close to the next one keeps the tab alone, and no text runs into a neighbour.
#[test]
fn a_marker_shows_its_comment_where_there_is_room() {
    let _turn = render_turn();
    let (mut h, _) = harness(None);
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 2.0, "comment": "Intro shot"})).unwrap();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 12.0, "comment": "Next"})).unwrap();
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 12.4, "comment": "Squeezed"})).unwrap();
    zoom(&mut h, 25.0);
    let (r0, label) = find(&h, "edit.marker.0").expect("the first marker's area");
    assert_eq!(label, "Intro shot");
    assert!(r0.width() > 40.0, "tab and text: {r0:?}");
    assert!((r0.min.x - (x_of(&h, 2.0) - 4.0)).abs() <= 1.0, "starts at the tab: {r0:?}");
    // 12.0 and 12.4 s are 10 px apart: the first has no room for text and the second does.
    let (r1, _) = find(&h, "edit.marker.1").expect("the second");
    let (r2, label2) = find(&h, "edit.marker.2").expect("the third");
    assert_eq!(label2, "Squeezed");
    assert!(r1.width() <= 9.0, "the tab alone: {r1:?}");
    assert!(r2.width() > 40.0, "{r2:?}");
    // Nothing overlaps: each area ends before the next marker's tab starts.
    assert!(r0.max.x < r1.min.x && r1.max.x <= r2.min.x + 4.0, "{r0:?} {r1:?} {r2:?}");
    // A marker without a comment is just "Marker".
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 20.0})).unwrap();
    h.run_steps(3);
    let (r, label) = find(&h, "edit.marker.3").expect("a plain marker");
    assert_eq!(label, "Marker");
    assert!(r.width() <= 9.0);
}

/// Item 1: Colour ▸ Green in a ruler marker's menu recolours it in one undo step.
#[test]
fn the_marker_menu_recolours_it_in_one_undo_step() {
    let _turn = render_turn();
    let (mut h, _) = harness(None);
    h.state_mut().session.execute("markers.set", json!({"new": true, "time": 2.0, "comment": "Cut here"})).unwrap();
    h.run_steps(3);
    let label = |h: &Harness<'_, EffectcraftApp>| h.state().session.active_comp().unwrap().markers[0].label;
    assert_ne!(label(&h), effectcraft_engine::color::Label::Green);
    let tab = rect(&h, "edit.marker.0");
    let at = pos2(x_of(&h, 2.0), tab.center().y);
    let steps = undo_steps(&h);
    right_click(&mut h, at);
    menu_pick(&mut h, &["Color", "Green"]);
    assert_eq!(label(&h), effectcraft_engine::color::Label::Green);
    assert_eq!(undo_steps(&h), steps + 1, "one undo step");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_ne!(label(&h), effectcraft_engine::color::Label::Green);
    // The menu's other rows are still there.
    right_click(&mut h, at);
    assert!(menu_row(&h, "Marker Settings...").is_some() && menu_row(&h, "Delete Marker").is_some());
    close_menu(&mut h);
}

/// Item 1: a layer marker on a clip's bar has the id `edit.clip.<layer>.marker.<index>`.
#[test]
fn a_layer_marker_on_a_bar_has_an_automation_id() {
    let _turn = render_turn();
    let (mut h, ids) = harness(None);
    h.state_mut().session.execute("markers.set", json!({"layer": ids.clip_a, "new": true, "time": 1.0, "comment": "On the clip"})).unwrap();
    h.run_steps(3);
    let (r, label) = find(&h, &format!("edit.clip.{}.marker.0", ids.clip_a)).expect("the layer marker's tab");
    assert_eq!(label, "On the clip");
    let bar = rect(&h, &format!("edit.clip.{}.video", ids.clip_a));
    assert!(bar.contains_rect(r), "{r:?} on {bar:?}");
}

/// Item 3: dragging `edit.divider` 60 px down gives the video section 60 px more (every track moves
/// down with it, the audio section too), and a double-click puts it back.
#[test]
fn dragging_the_divider_gives_the_video_section_room_and_a_double_click_resets() {
    let _turn = render_turn();
    let (mut h, _) = harness(None);
    let (v0, a0, d0) = (rect(&h, "edit.track.v.0").min.y, rect(&h, "edit.track.a.0").min.y, rect(&h, "edit.divider").min.y);
    let from = rect(&h, "edit.divider").center();
    press_and_move(&mut h, from, from + vec2(0.0, 60.0), Modifiers::NONE);
    release(&mut h, from + vec2(0.0, 60.0));
    let (v1, a1, d1) = (rect(&h, "edit.track.v.0").min.y, rect(&h, "edit.track.a.0").min.y, rect(&h, "edit.divider").min.y);
    assert!((d1 - d0 - 60.0).abs() <= 1.0, "the divider moved 60 px: {d0} -> {d1}");
    assert!((v1 - v0 - 60.0).abs() <= 1.0, "V1 moved with the room above it: {v0} -> {v1}");
    assert!((a1 - a0 - 60.0).abs() <= 1.0, "the audio section follows: {a0} -> {a1}");
    assert!((a1 - d1 - (a0 - d0)).abs() <= 1.0, "the audio section keeps its distance from the divider");
    // It does not go above its default place.
    let from = rect(&h, "edit.divider").center();
    press_and_move(&mut h, from, from - vec2(0.0, 200.0), Modifiers::NONE);
    release(&mut h, from - vec2(0.0, 200.0));
    assert!((rect(&h, "edit.divider").min.y - d0).abs() <= 1.0, "stops at the default place");
    // Drag it down again, then double-click.
    let from = rect(&h, "edit.divider").center();
    press_and_move(&mut h, from, from + vec2(0.0, 40.0), Modifiers::NONE);
    release(&mut h, from + vec2(0.0, 40.0));
    assert!(rect(&h, "edit.divider").min.y > d0 + 30.0);
    let at = rect(&h, "edit.divider").center();
    double_click(&mut h, at);
    assert!((rect(&h, "edit.divider").min.y - d0).abs() <= 1.0, "double-click resets");
}

/// Items 5 and 6: Ctrl-drag over the ruler plays snippets of the sequence's sound (mixed off the UI
/// thread: they arrive a moment later); a plain drag of the playhead stays silent.
#[test]
fn ctrl_drag_on_the_ruler_scrubs_the_sound_and_a_plain_drag_does_not() {
    let _turn = render_turn();
    let fake = Fake::default();
    let (mut h, _) = harness(Some(&fake));
    zoom(&mut h, 100.0);
    let y = rect(&h, "edit.ruler").center().y;
    let (a, b) = (pos2(x_of(&h, 1.0), y), pos2(x_of(&h, 2.5), y));
    press_and_move(&mut h, a, b, Modifiers::NONE);
    release(&mut h, b);
    assert!(h.state().scrub.is_none() && fake.0.lock().unwrap().is_none(), "a plain scrub is silent");
    assert!(h.state().session.time().seconds() > 2.0, "but it moved the playhead");
    press_and_move(&mut h, a, b, Modifiers::COMMAND);
    wait_for(|| fake.0.lock().unwrap().as_ref().is_some_and(|f| f.queued_frames() > 0));
    // While the drag lasts: an idle second closes the output, and the release steps take longer
    // than that (a harness step is 0.25 s).
    assert!(h.state().scrub.is_some(), "Ctrl-drag opened the scrub output");
    release(&mut h, b);
    let queued = fake.0.lock().unwrap().as_ref().map(|f| f.queued_frames()).unwrap_or(0);
    assert!(queued > 0, "a snippet was queued");
}

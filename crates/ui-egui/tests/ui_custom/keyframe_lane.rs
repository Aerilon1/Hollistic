//! The Edit timeline's keyframe lane, driven
//! with real pointer and key events (egui_kittest). A selected clip with keyframes shows a
//! "Keyframes" strip under its track; the twirl opens one row per animated property, whose
//! diamonds select, drag (by whole frames, on a trimmed and moved clip too), box-select, take the
//! key menu (Easy Ease, Toggle Hold, Time-Reverse), Delete and Ctrl+C / Ctrl+V onto another clip.

use effectcraft_engine::Session;
use effectcraft_engine::keyframe::{Interp, Keyframe};
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const FPS: f64 = 30.0;

fn layer_of(v: &serde_json::Value) -> u64 {
    v["layer"].as_u64().or_else(|| v["layers"][0].as_u64()).unwrap_or_else(|| panic!("no layer in {v}"))
}

/// A 10 s sequence: clip A (red, V1, 2-7 s) with Opacity keys at layer time 0.5 s and 2 s and a
/// Rotation key at 1 s; clip B (green, V2, 0-6 s) with none. A is selected, Snap is off.
fn harness() -> (Harness<'static, EffectcraftApp>, u64, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Keys", "width": 320, "height": 180, "frameRate": FPS, "duration": 10, "kind": "sequence"})).unwrap();
    let a = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 2.0, "duration": 5.0})).unwrap());
    let b = layer_of(&s.execute("clip.addLayer", json!({"kind": "solid", "color": "#00ff00", "lane": 1, "time": 0.0, "duration": 6.0})).unwrap());
    for (path, t, v) in [("transform/opacity", 0.5, json!(0)), ("transform/opacity", 2.0, json!(100)), ("transform/rotation", 1.0, json!(45))] {
        s.execute("prop.addKey", json!({"layer": a, "path": path, "time": t, "value": v})).unwrap();
    }
    s.execute("layer.select", json!({"layers": [a]})).unwrap();
    s.state.snapping = false;
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, a, b)
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<Rect> {
    h.state().auto.find(id).map(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id}"))
}

fn uid(h: &Harness<'_, EffectcraftApp>, layer: u64, path: &str) -> u64 {
    h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap().uid
}

fn keys(h: &Harness<'_, EffectcraftApp>, layer: u64, path: &str) -> Vec<Keyframe> {
    h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().props.prop(path).unwrap().keys.clone()
}

fn times(h: &Harness<'_, EffectcraftApp>, layer: u64, path: &str) -> Vec<f64> {
    keys(h, layer, path).iter().map(|k| (k.time.seconds() * 1000.0).round() / 1000.0).collect()
}

/// The diamond of `layer`'s property `uid` at comp time `secs`.
fn key_id(layer: u64, uid: u64, secs: f64) -> String {
    format!("edit.keys.{layer}.key.{uid}.{}", (secs * FPS).round() as i64)
}

/// Pixels per second of the Edit timeline now.
fn pps(h: &Harness<'_, EffectcraftApp>) -> f64 {
    let e = h.state().auto.find("edit.ruler").expect("the ruler");
    e.label.split(',').nth(1).and_then(|v| v.parse().ok()).expect("start,pps")
}

fn press(h: &mut Harness<'_, EffectcraftApp>, at: Pos2, button: egui::PointerButton, modifiers: Modifiers) {
    h.event(Event::PointerMoved(at));
    h.event(Event::ModifiersChanged(modifiers));
    h.step();
    h.event(Event::PointerButton { pos: at, button, pressed: true, modifiers });
    h.step();
    h.event(Event::PointerButton { pos: at, button, pressed: false, modifiers });
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    press(h, at, egui::PointerButton::Primary, Modifiers::NONE);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    h.event(Event::PointerButton { pos: from, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    for k in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (k as f32 / 12.0)));
        h.step();
    }
    h.event(Event::PointerButton { pos: to, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn key(h: &mut Harness<'_, EffectcraftApp>, k: Key, modifiers: Modifiers) {
    h.event(Event::Key { key: k, physical_key: None, pressed: true, repeat: false, modifiers });
    h.step();
    h.event(Event::Key { key: k, physical_key: None, pressed: false, repeat: false, modifiers });
    h.run_steps(3);
}

fn menu_pick(h: &mut Harness<'_, EffectcraftApp>, label: &str) {
    egui_kittest::kittest::Queryable::query_by_label(h, label).unwrap_or_else(|| panic!("no menu row {label}")).click();
    h.run_steps(3);
}

/// Opens A's lane (the twirl).
fn open_lane(h: &mut Harness<'_, EffectcraftApp>, a: u64) {
    let tw = rect(h, &format!("edit.keys.{a}.toggle"));
    click(h, tw.center());
}

/// Hollistic: a clip on a track below an open lane, dragged sideways, stays on its track (the lane
/// closed as the drag began, every track under it moved up, and the clip landed on another one).
#[test]
fn dragging_a_clip_below_an_open_lane_keeps_its_track() {
    let (mut h, a, b) = harness();
    let s = &mut h.state_mut().session;
    for (path, t, v) in [("transform/opacity", 0.5, json!(0)), ("transform/rotation", 1.0, json!(45)), ("transform/scale", 1.0, json!([50, 50]))] {
        s.execute("prop.addKey", json!({"layer": b, "path": path, "time": t, "value": v})).unwrap();
    }
    s.execute("layer.select", json!({"layers": [b]})).unwrap();
    h.run_steps(4);
    let shut = rect(&h, &format!("edit.clip.{a}.video"));
    open_lane(&mut h, b);
    let clip = rect(&h, &format!("edit.clip.{a}.video"));
    assert!(clip.min.y > shut.min.y + 20.0, "A lies below B's open lane: {clip:?}");
    let lane_and_start = |h: &Harness<'_, EffectcraftApp>, id: u64| {
        let l = h.state().session.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
        (l.clip.unwrap().video, l.in_point.seconds())
    };
    let from = pos2(clip.center().x, clip.max.y - 6.0);
    drag(&mut h, from, from + vec2(60.0, 0.0));
    let (lane, start) = lane_and_start(&h, a);
    assert_eq!(lane, Some(0), "still on V1");
    assert!(start > 2.1, "moved in time: {start}");
    assert_eq!(lane_and_start(&h, b).0, Some(1));
}

fn selected(h: &Harness<'_, EffectcraftApp>) -> Vec<(u64, u64, f64)> {
    let mut v: Vec<_> = h.state().session.state.selected_keys.iter().map(|k| (k.layer.0, k.prop, (k.time.seconds() * 1000.0).round() / 1000.0)).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v
}

/// The strip shows under the selected clip's track; the twirl opens a row per animated property
/// (none for B, which has no keys); deselecting the clip takes the lane away.
#[test]
fn the_lane_opens_under_the_selected_clip_with_a_row_per_animated_property() {
    let (mut h, a, b) = harness();
    let bar = rect(&h, &format!("edit.clip.{a}.video"));
    let strip = rect(&h, &format!("edit.keys.{a}.strip"));
    assert!(strip.min.y >= bar.max.y - 1.0 && strip.min.y <= bar.max.y + 4.0, "the strip sits under A's track: bar {bar:?}, strip {strip:?}");
    let (op, rot) = (uid(&h, a, "transform/opacity"), uid(&h, a, "transform/rotation"));
    assert!(find(&h, &format!("edit.keys.{a}.prop.{op}")).is_none(), "closed at first");
    // The merged diamonds: one per key time (comp 2.5, 3, 4 s).
    for f in [75, 90, 120] {
        assert!(find(&h, &format!("edit.keys.{a}.summary.{f}")).is_some(), "a merged diamond at frame {f}");
    }
    open_lane(&mut h, a);
    assert_eq!(h.state().auto.find(&format!("edit.keys.{a}.toggle")).unwrap().label, "Keyframes (open)");
    let op_row = rect(&h, &format!("edit.keys.{a}.prop.{op}"));
    let rot_row = rect(&h, &format!("edit.keys.{a}.prop.{rot}"));
    assert!(op_row.min.y > rot_row.min.y, "tree order: Rotation, then Opacity");
    // The group names its first row only.
    assert_eq!(h.state().auto.find(&format!("edit.keys.{a}.prop.{rot}")).unwrap().label, "Transform · Rotation");
    assert_eq!(h.state().auto.find(&format!("edit.keys.{a}.prop.{op}")).unwrap().label, "Opacity");
    assert!(find(&h, &key_id(a, op, 2.5)).is_some() && find(&h, &key_id(a, op, 4.0)).is_some() && find(&h, &key_id(a, rot, 3.0)).is_some());
    assert!(find(&h, &format!("edit.keys.{b}.strip")).is_none(), "B is not selected");
    // B selected (no keyframes): no lane at all.
    let bbar = rect(&h, &format!("edit.clip.{b}.video"));
    click(&mut h, bbar.center());
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(b)]);
    assert!(find(&h, &format!("edit.keys.{a}.strip")).is_none() && find(&h, &format!("edit.keys.{b}.strip")).is_none());
}

/// A click selects a key (and its property and clip), Shift-click and Ctrl-click add one, a click
/// on empty lane space deselects.
#[test]
fn clicks_select_keys_and_shift_or_ctrl_add() {
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let (op, rot) = (uid(&h, a, "transform/opacity"), uid(&h, a, "transform/rotation"));
    let at = rect(&h, &key_id(a, op, 2.5)).center();
    click(&mut h, at);
    assert_eq!(selected(&h), vec![(a, op, 0.5)]);
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(a)], "the clip stays selected");
    let at = rect(&h, &key_id(a, op, 4.0)).center();
    press(&mut h, at, egui::PointerButton::Primary, Modifiers::SHIFT);
    let at = rect(&h, &key_id(a, rot, 3.0)).center();
    press(&mut h, at, egui::PointerButton::Primary, Modifiers::COMMAND);
    let mut want = vec![(a, op, 0.5), (a, op, 2.0), (a, rot, 1.0)];
    want.sort_by(|x, y| x.partial_cmp(y).unwrap());
    assert_eq!(selected(&h), want);
    // Empty lane space (left of the keys, still inside the lane).
    let lane = rect(&h, &format!("edit.keys.{a}.lane"));
    let empty = pos2(rect(&h, &key_id(a, op, 2.5)).min.x - 40.0, rect(&h, &key_id(a, op, 2.5)).center().y);
    assert!(lane.contains(empty));
    click(&mut h, empty);
    assert!(selected(&h).is_empty(), "a click on empty lane space deselects the keys");
    // A click on the property's name selects all its keys.
    let at = rect(&h, &format!("edit.keys.{a}.prop.{op}")).center();
    click(&mut h, at);
    assert_eq!(selected(&h), vec![(a, op, 0.5), (a, op, 2.0)]);
}

/// Dragging a diamond moves the key by the frames dragged, in layer time, on a clip that was
/// trimmed (its in point moved, the keys stay) and moved on the timeline (the keys go along).
#[test]
fn dragging_a_diamond_moves_its_key_on_a_trimmed_and_moved_clip() {
    let (mut h, a, _) = harness();
    // Trim A's in point (2 s → 2.4 s), then move A 1 s later. Its keys are layer time, so they
    // are drawn at `start + key time`, wherever the trim and the move left the clip's start.
    let start = {
        let s = &mut h.state_mut().session;
        s.set_time(effectcraft_engine::time::Tick::from_seconds_f64(2.4));
        s.execute("clip.trimToTime", json!({"edge": "in"})).unwrap();
        let trimmed = s.active_comp().unwrap().layer(LayerId(a)).unwrap().clone();
        assert!(trimmed.in_point.seconds() > trimmed.start_time.seconds() + 0.3, "trimmed: in {:?}, start {:?}", trimmed.in_point, trimmed.start_time);
        s.execute("clip.move", json!({"layers": [a], "delta": 1.0})).unwrap();
        let l = s.active_comp().unwrap().layer(LayerId(a)).unwrap().clone();
        assert!((l.start_time.seconds() - trimmed.start_time.seconds() - 1.0).abs() < 1e-6, "moved 1 s");
        l.start_time.seconds()
    };
    h.run_steps(3);
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = start + 0.5;
    assert!((at - 2.5).abs() > 0.4, "the key's comp time changed: {at}");
    assert!(find(&h, &key_id(a, op, 2.5)).is_none(), "nothing left where the key was");
    let k = rect(&h, &key_id(a, op, at));
    // Where the timeline puts that comp time: the ruler's mapping.
    let x_of = |h: &Harness<'_, EffectcraftApp>, secs: f64| {
        let e = h.state().auto.find("edit.ruler").unwrap();
        let mut it = e.label.split(',').map(|v| v.parse::<f64>().unwrap());
        let (s0, pps) = (it.next().unwrap(), it.next().unwrap());
        let ruler = rect(h, "edit.ruler");
        ruler.min.x + 6.0 + ((secs - s0) * pps) as f32
    };
    assert!((k.center().x - x_of(&h, at)).abs() < 1.5, "the key is drawn at comp {at} s: {} vs {}", k.center().x, x_of(&h, at));
    // 15 frames (0.5 s) to the right.
    let dx = (0.5 * pps(&h)) as f32;
    drag(&mut h, k.center(), k.center() + vec2(dx, 0.0));
    assert_eq!(times(&h, a, "transform/opacity"), vec![1.0, 2.0], "moved by 15 frames in layer time");
    assert!(find(&h, &key_id(a, op, at + 0.5)).is_some(), "drawn 0.5 s later now");
    // One undo step.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(times(&h, a, "transform/opacity"), vec![0.5, 2.0]);
}

/// A drag on empty lane space draws a box; the keys it touches are selected.
#[test]
fn a_selection_box_selects_the_keys_it_touches() {
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let (op, rot) = (uid(&h, a, "transform/opacity"), uid(&h, a, "transform/rotation"));
    let k1 = rect(&h, &key_id(a, op, 2.5));
    let k2 = rect(&h, &key_id(a, rot, 3.0));
    // From empty space left of the Opacity key at 2.5 s to just past the Rotation key at 3 s, over
    // both rows (the Opacity key at 4 s stays out).
    let (top, bottom) = (k1.center().y.min(k2.center().y) - 3.0, k1.center().y.max(k2.center().y) + 3.0);
    let from = pos2(k1.min.x - 12.0, top);
    let to = pos2(k2.max.x + 2.0, bottom);
    drag(&mut h, from, to);
    let mut want = vec![(a, op, 0.5), (a, rot, 1.0)];
    want.sort_by(|x, y| x.partial_cmp(y).unwrap());
    assert_eq!(selected(&h), want);
}

/// Easy Ease and Toggle Hold from a key's right-click menu act on the selected keys; Delete
/// removes them, not the clip, while the lane has focus.
#[test]
fn the_key_menu_eases_and_holds_and_delete_removes_the_keys() {
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = rect(&h, &format!("edit.keys.{a}.prop.{op}")).center();
    click(&mut h, at);
    assert_eq!(selected(&h).len(), 2);
    let at = rect(&h, &key_id(a, op, 2.5)).center();
    press(&mut h, at, egui::PointerButton::Secondary, Modifiers::NONE);
    menu_pick(&mut h, "Easy Ease");
    for k in keys(&h, a, "transform/opacity") {
        assert_eq!((k.in_interp, k.out_interp), (Interp::Bezier, Interp::Bezier), "Easy Ease: {k:?}");
    }
    let at = rect(&h, &key_id(a, op, 4.0)).center();
    press(&mut h, at, egui::PointerButton::Secondary, Modifiers::NONE);
    menu_pick(&mut h, "Toggle Hold Keyframe");
    assert!(keys(&h, a, "transform/opacity").iter().all(|k| k.out_interp == Interp::Hold), "Hold");
    // Delete with the lane focused: the keys go, the clip stays.
    h.state_mut().ui.focused = PanelKind::Timeline;
    assert!(h.state().ui.timeline.keys_focus, "the lane has focus");
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert!(keys(&h, a, "transform/opacity").is_empty(), "the keys are deleted");
    assert!(h.state().session.active_comp().unwrap().layer(LayerId(a)).is_some(), "the clip is not");
}

/// Time-Reverse Keyframes from the key menu swaps the selected keys' values.
#[test]
fn time_reverse_from_the_key_menu() {
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = rect(&h, &format!("edit.keys.{a}.prop.{op}")).center();
    click(&mut h, at);
    let at = rect(&h, &key_id(a, op, 2.5)).center();
    press(&mut h, at, egui::PointerButton::Secondary, Modifiers::NONE);
    menu_pick(&mut h, "Time-Reverse Keyframes");
    let v: Vec<_> = keys(&h, a, "transform/opacity").iter().map(|k| k.value.clone()).collect();
    assert_eq!(v, vec![effectcraft_engine::keyframe::Value::Scalar(100.0), effectcraft_engine::keyframe::Value::Scalar(0.0)]);
}

/// Ctrl+C in the lane copies the selected keys (not the clip); after a click on clip B, Ctrl+V
/// pastes them onto B at the playhead.
#[test]
fn ctrl_c_and_ctrl_v_copy_the_keys_onto_another_clip() {
    let (mut h, a, b) = harness();
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = rect(&h, &format!("edit.keys.{a}.prop.{op}")).center();
    click(&mut h, at);
    h.state_mut().ui.focused = PanelKind::Timeline;
    let ctrl = Modifiers { ctrl: true, command: true, ..Default::default() };
    h.input_mut().events.push(Event::ModifiersChanged(ctrl));
    h.input_mut().events.push(Event::Copy);
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(2);
    assert!(h.state().session.state.clip_is_keys, "the keys were copied, not the clip");
    // Click B, put the playhead at 1 s and paste.
    let at = rect(&h, &format!("edit.clip.{b}.video")).center();
    click(&mut h, at);
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(b)]);
    assert!(!h.state().ui.timeline.keys_focus, "a click on a clip takes the focus from the lane");
    h.state_mut().session.set_time(effectcraft_engine::time::Tick::from_seconds_f64(1.0));
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.input_mut().events.push(Event::ModifiersChanged(ctrl));
    h.input_mut().events.push(Event::Paste("x".into()));
    h.step();
    h.event(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
    assert_eq!(times(&h, b, "transform/opacity"), vec![1.0, 2.5], "pasted onto B at the playhead, 1.5 s apart");
    assert_eq!(h.state().session.active_comp().unwrap().layers.len(), 2, "no clip was pasted");
    // B has keys now: its lane shows.
    assert!(find(&h, &format!("edit.keys.{b}.strip")).is_some());
}

/// Alt+Right moves the selected keys a frame later while the lane has focus (it moves clips
/// otherwise).
#[test]
fn alt_right_nudges_the_keys_while_the_lane_has_focus() {
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = rect(&h, &key_id(a, op, 2.5)).center();
    click(&mut h, at);
    h.state_mut().ui.focused = PanelKind::Timeline;
    let start = h.state().session.active_comp().unwrap().layer(LayerId(a)).unwrap().start_time;
    key(&mut h, Key::ArrowRight, Modifiers::ALT);
    assert_eq!(times(&h, a, "transform/opacity"), vec![0.533, 2.0], "the key moved a frame");
    assert_eq!(h.state().session.active_comp().unwrap().layer(LayerId(a)).unwrap().start_time, start, "the clip did not");
}

/// Hundreds of keys: only the diamonds in view are drawn and given widgets.
#[test]
fn only_the_keys_in_view_are_drawn() {
    let (mut h, a, _) = harness();
    {
        let s = &mut h.state_mut().session;
        for f in 0..150 {
            let t = f as f64 / FPS;
            for path in ["transform/opacity", "transform/rotation"] {
                s.execute("prop.addKey", json!({"layer": a, "path": path, "time": t, "value": f})).unwrap();
            }
        }
    }
    h.run_steps(2);
    open_lane(&mut h, a);
    let count = |h: &Harness<'_, EffectcraftApp>| h.state().auto.elements.iter().filter(|e| e.id.starts_with(&format!("edit.keys.{a}.key."))).count();
    let all = count(&h);
    assert!(all >= 300, "all {all} keys show when the whole sequence is in view");
    // Zoom in: about 1 s of the 5 s of keys is in view.
    h.state_mut().ui.timeline.pps = Some(1400.0);
    h.state_mut().ui.timeline.start = 2.0;
    h.run_steps(3);
    let shown = count(&h);
    assert!(shown > 0 && shown < all / 3, "{shown} of {all} keys have widgets");
}

/// Hollistic: right-click a diamond ▸ Curve After Keyframe ▸ Fast shapes only the side after it
/// (`keys.curve`), and ▸ Curve Before Keyframe ▸ Hold holds the previous value up to it.
#[test]
fn the_key_menu_curves_one_side_of_a_key() {
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = rect(&h, &key_id(a, op, 2.5)).center();
    press(&mut h, at, egui::PointerButton::Secondary, Modifiers::NONE);
    menu_pick(&mut h, "Curve After Keyframe");
    menu_pick(&mut h, "Fast");
    let k = keys(&h, a, "transform/opacity");
    assert_eq!((k[0].in_interp, k[0].out_interp), (Interp::Linear, Interp::Bezier), "{:?}", k[0]);
    // 0 → 100 over 1.5 s: Fast leaves at 2.25 × the average speed.
    assert!((k[0].out_ease[0].speed - 150.0).abs() < 1e-6, "{:?}", k[0].out_ease);
    assert_eq!(k[1].in_interp, Interp::Linear, "the next key's side is untouched");
    // One undo step.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    assert_eq!(keys(&h, a, "transform/opacity")[0].out_interp, Interp::Linear, "undone in one step");
    h.state_mut().session.execute("edit.redo", json!({})).unwrap();
    h.run_steps(3);
    let at = rect(&h, &key_id(a, op, 4.0)).center();
    press(&mut h, at, egui::PointerButton::Secondary, Modifiers::NONE);
    menu_pick(&mut h, "Curve Before Keyframe");
    menu_pick(&mut h, "Hold");
    let k = keys(&h, a, "transform/opacity");
    assert_eq!((k[0].out_interp, k[1].in_interp), (Interp::Hold, Interp::Hold));
}

/// Hollistic: the stopwatch's first keyframe opens the clip's keyframe lane at that setting; a
/// stopwatch on a clip whose lane is open already leaves it as it is.
#[test]
fn the_first_stopwatch_click_opens_the_keyframe_lane() {
    let (mut h, _, b) = harness();
    h.state_mut().set_workspace("Editing");
    h.state_mut().session.execute("effect.apply", json!({"layers": [b], "effect": "ec.blur.gaussian"})).unwrap();
    h.run_steps(5);
    let bbar = rect(&h, &format!("edit.clip.{b}.video"));
    click(&mut h, bbar.center());
    h.run_steps(4);
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(b)]);
    assert!(!h.state().ui.timeline.key_lanes.contains(&b));
    let blur = uid(&h, b, "effects/#1/blurriness");
    let sw = format!("effectControls.prop.{blur}.stopwatch");
    let ids: Vec<String> = h.state().auto.latest().iter().filter(|e| e.id.starts_with("effectControls.")).map(|e| format!("{} {}", e.id, e.label)).collect();
    let at = find(&h, &sw).unwrap_or_else(|| panic!("no {sw} in {ids:#?}")).center();
    click(&mut h, at);
    assert_eq!(keys(&h, b, "effects/#1/blurriness").len(), 1, "the stopwatch made the first keyframe");
    assert!(h.state().ui.timeline.key_lanes.contains(&b), "B's lane opened");
    h.run_steps(3);
    assert!(find(&h, &format!("edit.keys.{b}.prop.{blur}")).is_some(), "with B's Blurriness row");
    // Off, then on again after the lane was closed by hand: it opens again; turning animation
    // off opens nothing.
    h.state_mut().ui.timeline.key_lanes.remove(&b);
    let at = rect(&h, &sw).center();
    click(&mut h, at);
    assert!(keys(&h, b, "effects/#1/blurriness").is_empty());
    assert!(!h.state().ui.timeline.key_lanes.contains(&b), "turning animation off opens nothing");
    let at = rect(&h, &sw).center();
    click(&mut h, at);
    assert!(h.state().ui.timeline.key_lanes.contains(&b));
}

/// After Delete removed the lane's selected keys, the clip stays selected with no
/// keys: a second Delete deletes the clip the Edit view's way (`clip.delete`), not as a layer.
#[test]
fn delete_after_the_keys_are_gone_deletes_the_clip_as_a_clip() {
    let _turn = crate::common::turn();
    let (mut h, a, _) = harness();
    open_lane(&mut h, a);
    let op = uid(&h, a, "transform/opacity");
    let at = rect(&h, &key_id(a, op, 2.5)).center();
    click(&mut h, at);
    h.state_mut().ui.focused = PanelKind::Timeline;
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert_eq!(times(&h, a, "transform/opacity"), vec![2.0], "the key went");
    assert_eq!(h.state().session.history.undo.last().map(|u| u.0.clone()).as_deref(), Some("Delete Keyframes"));
    assert_eq!(h.state().session.state.selected_layers, vec![LayerId(a)], "the clip is still selected");
    h.state_mut().ui.focused = PanelKind::Timeline;
    key(&mut h, Key::Delete, Modifiers::NONE);
    assert!(h.state().session.active_comp().unwrap().layer(LayerId(a)).is_none(), "the clip went");
    let label = h.state().session.history.undo.last().map(|u| u.0.clone()).unwrap_or_default();
    assert!(label == "Delete Clip" || label == "Ripple Delete", "deleted as a clip: {label}");
}

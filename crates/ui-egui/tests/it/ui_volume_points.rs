//! Hollistic: volume points on an audio clip's level line. A click on the line adds a point
//! (one undo step), a drag on a point changes its level and time (one undo step), a click and
//! Delete or a double-click removes one; each point has an automation id with its level in dB.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::color::Label;
use effectcraft_engine::project::{Footage, FootageKind, ItemKind, LayerId};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, pos2};
use egui_kittest::Harness;
use serde_json::json;

/// A sequence with one 8 s sound clip at 1 s (no picture), on A1.
fn harness() -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Volume", "width": 320, "height": 180, "frameRate": 30, "duration": 12, "kind": "sequence"})).unwrap();
    let f = Footage {
        path: "tone.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(30, 1),
        duration: Tick::from_seconds_f64(8.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Tone", Label::SeaFoam, None, ItemKind::Footage(f));
    s.execute("clip.add", json!({"item": item.0, "time": 1.0})).unwrap();
    let layer = s.active_comp().unwrap().layers.iter().find(|l| l.props.prop("audio/levels").is_some()).unwrap().id.0;
    s.execute("layer.select", json!({"layers": []})).unwrap();
    // Frames at 60 per second, so two clicks a few frames apart make a double-click.
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).with_step_dt(1.0 / 60.0).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    (h, layer)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> egui::Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}"));
    egui::Rect::from_min_size(pos2(e.rect[0], e.rect[1]), egui::vec2(e.rect[2], e.rect[3]))
}

fn press(h: &mut Harness<'_, EffectcraftApp>, p: Pos2, pressed: bool) {
    h.event(Event::PointerButton { pos: p, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
    h.step();
}

fn click(h: &mut Harness<'_, EffectcraftApp>, p: Pos2) {
    h.event(Event::PointerMoved(p));
    h.step();
    press(h, p, true);
    press(h, p, false);
    h.run_steps(3);
}

fn drag(h: &mut Harness<'_, EffectcraftApp>, from: Pos2, to: Pos2) {
    h.event(Event::PointerMoved(from));
    h.step();
    press(h, from, true);
    for i in 1..=12 {
        h.event(Event::PointerMoved(from + (to - from) * (i as f32 / 12.0)));
        h.step();
    }
    press(h, to, false);
    h.run_steps(3);
}

/// (layer time s, left dB) of the clip's Audio Levels keys.
fn keys(h: &Harness<'_, EffectcraftApp>, layer: u64) -> Vec<(f64, f64)> {
    let l = h.state().session.active_comp().unwrap().layer(LayerId(layer)).unwrap().clone();
    l.props.prop("audio/levels").unwrap().keys.iter().map(|k| (k.time.seconds(), k.value.as_vec2()[0])).collect()
}

fn steps(h: &Harness<'_, EffectcraftApp>) -> usize {
    h.state().session.history.undo.len()
}

#[test]
fn volume_points_add_drag_and_delete_on_the_level_line() {
    let (mut h, layer) = harness();
    let line = rect(&h, &format!("edit.clip.{layer}.level"));
    assert!(h.state().auto.find(&format!("edit.clip.{layer}.level.0")).is_none(), "no points yet");
    // A click on the line adds a point at the line's level, as one undo step.
    let before = steps(&h);
    click(&mut h, pos2(line.min.x + line.width() * 0.3, line.center().y));
    assert_eq!(keys(&h, layer).len(), 1, "{:?}", keys(&h, layer));
    assert!(keys(&h, layer)[0].1.abs() < 0.05, "on the line's level (0 dB)");
    assert_eq!(steps(&h), before + 1);
    // A second point further right.
    h.run_steps(60);
    let line = rect(&h, &format!("edit.clip.{layer}.level"));
    click(&mut h, pos2(line.min.x + line.width() * 0.7, line.center().y));
    let k = keys(&h, layer);
    assert_eq!(k.len(), 2, "{k:?}");
    assert!(k[0].0 < k[1].0);
    let p1 = rect(&h, &format!("edit.clip.{layer}.level.1"));
    assert!(h.state().auto.find(&format!("edit.clip.{layer}.level.1")).unwrap().label.contains("dB"));
    // Dragging the second point down lowers it and moves it later, as one undo step.
    let before = steps(&h);
    drag(&mut h, p1.center(), p1.center() + egui::vec2(25.0, 12.0));
    let after = keys(&h, layer);
    assert_eq!(after.len(), 2, "{after:?}");
    assert!(after[1].1 < -0.5, "lower: {after:?}");
    assert!(after[1].0 > k[1].0, "later: {after:?} (was {k:?})");
    assert!((after[0].0 - k[0].0).abs() < 1e-9 && after[0].1.abs() < 0.05, "the other point stays");
    assert_eq!(steps(&h), before + 1, "one undo step for the drag");
    let label = h.state().auto.find(&format!("edit.clip.{layer}.level.1")).unwrap().label.clone();
    assert!(label.starts_with('-') && label.ends_with("dB"), "{label}");
    // Sideways it stops a frame after the first point.
    let p1 = rect(&h, &format!("edit.clip.{layer}.level.1"));
    let p0 = rect(&h, &format!("edit.clip.{layer}.level.0"));
    drag(&mut h, p1.center(), pos2(p0.center().x - 200.0, p1.center().y));
    let k = keys(&h, layer);
    assert!(k[1].0 > k[0].0 && (k[1].0 - k[0].0 - 1.0 / 30.0).abs() < 1e-3, "kept after its neighbour: {k:?}");
    // A click selects the first point, Delete removes it.
    h.run_steps(60);
    let p0 = rect(&h, &format!("edit.clip.{layer}.level.0"));
    click(&mut h, p0.center());
    assert_eq!(h.state().session.state.selected_keys.len(), 1, "the point is selected");
    h.event(Event::Key { key: Key::Delete, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert_eq!(keys(&h, layer).len(), 1, "Delete removed it: {:?}", keys(&h, layer));
    // A double-click removes the last one.
    h.run_steps(60);
    let p = rect(&h, &format!("edit.clip.{layer}.level.0")).center();
    h.event(Event::PointerMoved(p));
    h.step();
    for _ in 0..2 {
        press(&mut h, p, true);
        press(&mut h, p, false);
    }
    h.run_steps(3);
    assert!(keys(&h, layer).is_empty(), "{:?}", keys(&h, layer));
    // Undo brings it back.
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(keys(&h, layer).len(), 1);
    // A double-click on the line adds one point: its second click doesn't remove it again.
    h.run_steps(60);
    let line = rect(&h, &format!("edit.clip.{layer}.level"));
    let p = pos2(line.min.x + line.width() * 0.1, line.center().y);
    h.event(Event::PointerMoved(p));
    h.step();
    for _ in 0..2 {
        press(&mut h, p, true);
        press(&mut h, p, false);
    }
    h.run_steps(3);
    assert_eq!(keys(&h, layer).len(), 2, "{:?}", keys(&h, layer));
}

/// With the clip itself selected, Delete still removes the clicked point, not the clip.
#[test]
fn delete_removes_the_clicked_point_of_a_selected_clip() {
    let (mut h, layer) = harness();
    for f in [0.3, 0.7] {
        let line = rect(&h, &format!("edit.clip.{layer}.level"));
        click(&mut h, pos2(line.min.x + line.width() * f, line.center().y));
        h.run_steps(60);
    }
    h.state_mut().session.execute("layer.select", json!({"layers": [layer]})).unwrap();
    h.run_steps(3);
    let p = rect(&h, &format!("edit.clip.{layer}.level.0"));
    click(&mut h, p.center());
    h.event(Event::Key { key: Key::Delete, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    assert!(h.state().session.active_comp().unwrap().layer(LayerId(layer)).is_some(), "the clip stays");
    assert_eq!(keys(&h, layer).len(), 1, "the point is gone");
}

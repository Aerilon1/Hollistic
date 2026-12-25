//! The Tracker panel's track-quality strip: red cells where a point's confidence is
//! below the threshold, "Track lost at frame N" with Go to, and the Re-track / Replace Screen
//! buttons.

use effectcraft_engine::Session;
use effectcraft_engine::project::{Node, Value};
use effectcraft_engine::test_support::layer_mut;
use effectcraft_engine::time::FrameRate;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use effectcraft_ui_egui::panels::tracker_screen::{Quality, lost_text};
use egui::{Event, Modifiers, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const FPS: f64 = 30.0;

/// A perspective tracker on "Plate" with confidence keys on frames 0..20, low on 12..=14.
fn session() -> (Session, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Track", "width": 640, "height": 360, "frameRate": FPS, "duration": 2})).unwrap();
    let plate = s.execute("layer.newSolid", json!({"name": "Plate", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.newSolid", json!({"name": "Screen", "width": 80, "height": 80})).unwrap();
    s.execute("layer.select", json!({"layers": [plate]})).unwrap();
    s.execute("track.new", json!({"layer": plate, "kind": "perspective"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let fr = FrameRate::new(30, 1);
    s.edit("confidence", None, |p, _| {
        let l = layer_mut(p, cid, effectcraft_engine::project::LayerId(plate))?;
        let uid = l.trackers().next().map(|(g, _)| g.uid).unwrap();
        let g = l.props.find_group_mut(uid).unwrap();
        for c in &mut g.children {
            if let Node::Group(tp) = c {
                let pr = tp.get_mut("confidence").unwrap();
                for f in 0..20 {
                    let v = if (12..=14).contains(&f) { 20.0 } else { 100.0 };
                    effectcraft_engine::project::keyframe::set_key(&mut pr.keys, effectcraft_engine::project::Keyframe::new(fr.tick_of(f), Value::Scalar(v)));
                }
            }
        }
        Ok(())
    })
    .unwrap();
    (s, plate)
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: egui::Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

#[test]
fn the_first_lost_frame_is_named() {
    let (s, plate) = session();
    let comp = s.active_comp().unwrap();
    let layer = comp.layer(effectcraft_engine::project::LayerId(plate)).unwrap();
    let uid = layer.trackers().next().unwrap().0.uid;
    let q = Quality::of(layer, uid).unwrap();
    assert_eq!(q.keys.len(), 20);
    assert_eq!(lost_text(comp, layer, &q).as_deref(), Some("Track lost at frame 12"));
}

#[test]
fn the_panel_shows_the_strip_and_go_to_jumps_to_the_lost_frame() {
    let _turn = crate::common::turn();
    let (s, _) = session();
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::Tracker);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1800.0)).build_eframe(|_| app);
    h.run_steps(4);
    let strip = rect(&h, "tracker.quality");
    assert!(strip.width() > 50.0);
    let _ = rect(&h, "tracker.retrackFromHere");
    let _ = rect(&h, "tracker.replaceScreen");
    let go = rect(&h, "tracker.goToLost").center();
    click(&mut h, go);
    let t = h.state().session.time().seconds();
    assert!((t - 12.0 / FPS).abs() < 1e-6, "went to {t}");
}

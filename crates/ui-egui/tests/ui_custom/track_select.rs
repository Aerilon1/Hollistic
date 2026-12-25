//! Track Select Forward in the Edit timeline.

#[allow(unused_imports)]
use crate::common::DockTest as _;
use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Key, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

type App<'a> = Harness<'a, EffectcraftApp>;

fn show(s: Session, panel: PanelKind) -> App<'static> {
    let mut app = EffectcraftApp::new(s);
    app.show_panel(panel);
    let mut h = Harness::builder().with_size(vec2(1700.0, 1100.0)).build_eframe(|_| app);
    h.run_steps(5);
    h
}

fn rect(h: &App<'_>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn button(h: &mut App<'_>, pos: Pos2, pressed: bool, modifiers: Modifiers) {
    h.input_mut().events.push(Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers });
    h.step();
}

fn click(h: &mut App<'_>, at: Pos2, modifiers: Modifiers) {
    h.input_mut().events.push(Event::ModifiersChanged(modifiers));
    h.input_mut().events.push(Event::PointerMoved(at));
    h.step();
    button(h, at, true, modifiers);
    button(h, at, false, modifiers);
    h.input_mut().events.push(Event::ModifiersChanged(Modifiers::NONE));
    h.run_steps(3);
}

/// Three clips on V1 (0, 4 and 8 s) and one on V2 (5 s).
#[test]
fn track_select_forward_takes_the_clip_and_all_after_it() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let clip = s.execute("comp.new", json!({"name": "A", "width": 160, "height": 90, "frameRate": 30, "duration": 3, "open": false})).unwrap()["comp"].clone();
    s.execute("comp.open", json!({"comp": master})).unwrap();
    for (lane, time) in [(0, 0), (0, 4), (0, 8), (1, 5)] {
        s.execute("clip.add", json!({"item": clip, "lane": lane, "time": time})).unwrap();
    }
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let mut h = show(s, PanelKind::Timeline);
    let at = |h: &App<'_>, t: f64| {
        let c = h.state().session.active_comp().unwrap();
        c.layers.iter().find(|l| (l.in_point.seconds() - t).abs() < 0.02).unwrap_or_else(|| panic!("no clip at {t}")).id.0
    };
    let body = |h: &App<'_>, id: u64| {
        let r = rect(h, &format!("edit.clip.{id}.video"));
        pos2(r.center().x, r.center().y + 6.0)
    };
    let starts = |h: &App<'_>| {
        let c = h.state().session.active_comp().unwrap();
        let sel = &h.state().session.state.selected_layers;
        let mut v: Vec<i64> = c.layers.iter().filter(|l| sel.contains(&l.id)).map(|l| l.in_point.seconds().round() as i64).collect();
        v.sort_unstable();
        v
    };
    // A picks the tool in the Edit view.
    h.state_mut().ui.focused = PanelKind::Timeline;
    h.input_mut().events.push(Event::Key { key: Key::A, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::NONE });
    h.input_mut().events.push(Event::Key { key: Key::A, physical_key: None, pressed: false, repeat: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
    let second = body(&h, at(&h, 4.0));
    click(&mut h, second, Modifiers::NONE);
    assert_eq!(starts(&h), [4, 5, 8], "the clip and all after it, on every track");
    click(&mut h, second, Modifiers::SHIFT);
    assert_eq!(starts(&h), [4, 8], "Shift: its own track");
    // A drag takes them along in one step; the first clip stays.
    let (from, undo) = (second, h.state().session.history.undo.len());
    let px = body(&h, at(&h, 8.0)).x - from.x;
    h.input_mut().events.push(Event::PointerMoved(from));
    h.step();
    button(&mut h, from, true, Modifiers::NONE);
    let to = from + vec2(px / 2.0, 0.0);
    for k in 1..=10 {
        h.input_mut().events.push(Event::PointerMoved(from + (to - from) * (k as f32 / 10.0)));
        h.step();
    }
    button(&mut h, to, false, Modifiers::NONE);
    h.run_steps(3);
    assert_eq!(starts(&h), [6, 7, 10]);
    assert_eq!(h.state().session.active_comp().unwrap().layers.iter().filter(|l| l.in_point.seconds() < 0.01).count(), 1);
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
}

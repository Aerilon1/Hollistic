//! Match Colour to: the Edit view's clip menu and the Layer view's layer menu list
//! the other clips with a picture, and a pick runs `color.match` (a Lumetri Color on the clip, one
//! undo step). These draw the app, so they take turns.

use effectcraft_engine::Session;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const FPS: f64 = 30.0;

struct Ids {
    /// "Day" (4 s) on V1 at 0 s: a gradient.
    day: u64,
    /// "Night" (4 s) on V1 at 4 s: the same gradient, cooled and darkened.
    night: u64,
    /// An adjustment solid: never a reference, nothing to grade.
    tone: u64,
}

/// A 4 s precomp holding a solid with a 4-Color Gradient, graded by `grade` (Lumetri values).
fn shot(s: &mut Session, name: &str, grade: &[(&str, f64)]) -> u64 {
    let item = s.execute("comp.new", json!({"name": name, "width": 160, "height": 90, "frameRate": FPS, "duration": 4})).unwrap()["comp"].as_u64().unwrap();
    let l = s.execute("layer.newSolid", json!({"color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("effect.apply", json!({"effect": "ec.generate.fourcolor", "layers": [l]})).unwrap();
    if !grade.is_empty() {
        s.execute("effect.apply", json!({"effect": "ec.color.lumetri", "layers": [l]})).unwrap();
        for (id, v) in grade {
            s.execute("prop.set", json!({"layer": l, "path": format!("effects/#2/{id}"), "value": v})).unwrap();
        }
    }
    item
}

fn harness() -> (Harness<'static, EffectcraftApp>, Ids) {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": FPS, "duration": 30})).unwrap();
    let master = s.active_comp_id().unwrap().0;
    let day = shot(&mut s, "Day", &[]);
    let night = shot(&mut s, "Night", &[("basicCorrection/whiteBalance/temperature", -50.0), ("basicCorrection/tone/exposure", -1.0)]);
    s.execute("comp.open", json!({"comp": master})).unwrap();
    let day = s.execute("clip.add", json!({"item": day, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let night = s.execute("clip.add", json!({"item": night, "lane": 0, "time": 4})).unwrap()["layer"].as_u64().unwrap();
    let tone = s.execute("layer.newSolid", json!({"name": "Tone", "color": "#808080"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.setSwitch", json!({"layers": [tone], "switch": "adjustment", "value": true})).unwrap();
    s.execute("layer.select", json!({"layers": []})).unwrap();
    let app = EffectcraftApp::new(s);
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(4);
    (h, Ids { day, night, tone })
}

fn centre(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])).center()
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = centre(h, id);
    for pressed in [true, false] {
        h.event(Event::PointerMoved(at));
        h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn row<'a>(h: &'a Harness<'_, EffectcraftApp>, label: &'a str) -> Option<egui_kittest::Node<'a>> {
    egui_kittest::kittest::Queryable::query_by_label(h, label)
}

fn pick(h: &mut Harness<'_, EffectcraftApp>, labels: &[&str]) {
    for l in labels {
        row(h, l).unwrap_or_else(|| panic!("no menu row {l}")).click();
        h.run_steps(3);
    }
}

fn lumetris(h: &Harness<'_, EffectcraftApp>, layer: u64) -> usize {
    let comp = h.state().session.active_comp().unwrap();
    comp.layer(LayerId(layer)).and_then(|l| l.effects()).map_or(0, |fx| fx.groups().filter(|g| g.match_id == "ec.color.lumetri").count())
}

#[test]
fn the_clip_menu_matches_a_clip_to_another_in_one_undo_step() {
    let _turn = crate::common::turn();
    let (mut h, ids) = harness();
    right_click(&mut h, &format!("edit.clip.{}.video", ids.night));
    // The other picture clip is offered (named with its in point); the night clip itself and the
    // adjustment layer are not.
    pick(&mut h, &["Match Color to"]);
    assert!(row(&h, "Night  0:00:04:00").is_none());
    assert!(row(&h, "Tone  0:00:00:00").is_none(), "an adjustment layer is no reference");
    let steps = h.state().session.history.undo.len();
    pick(&mut h, &["Day  0:00:00:00"]);
    assert_eq!(lumetris(&h, ids.night), 1, "Night got a Lumetri Color");
    assert_eq!(lumetris(&h, ids.day), 0, "the reference is untouched");
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
    let temp = h
        .state()
        .session
        .active_comp()
        .unwrap()
        .layer(LayerId(ids.night))
        .unwrap()
        .effects()
        .unwrap()
        .groups()
        .last()
        .unwrap()
        .prop("basicCorrection/whiteBalance/temperature")
        .unwrap()
        .value
        .as_f64();
    assert!(temp > 20.0, "the cooled shot is warmed back: {temp}");
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    h.run_steps(2);
    assert_eq!(lumetris(&h, ids.night), 0);
}

/// A selection mixing a picture clip with a layer that has none (an adjustment layer
/// here; a sound clip, a text or null layer the same) matched nothing: `color.match` refused the
/// whole match on the adjustment layer. The menu now sends only the clips it can grade.
#[test]
fn a_mixed_selection_matches_its_picture_clips() {
    let _turn = crate::common::turn();
    let (mut h, ids) = harness();
    h.state_mut().session.execute("layer.select", json!({"layers": [ids.day, ids.tone]})).unwrap();
    h.run_steps(3);
    // The clip's menu on the Edit timeline (the Layer view's row menu before).
    right_click(&mut h, &format!("edit.clip.{}.video", ids.day));
    pick(&mut h, &["Match Color to", "Night  0:00:04:00"]);
    assert_eq!(lumetris(&h, ids.day), 1, "Day got a Lumetri Color");
    assert_eq!(lumetris(&h, ids.tone), 0, "the adjustment layer is left alone");
}

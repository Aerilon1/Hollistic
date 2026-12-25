//! The Effects page opens on the Essentials list with an "All
//! effects" switch, a search covers every effect, hidden effects are never listed, and the
//! Filters tab adds a colour filter to the selected clip.

use effectcraft_engine::Session;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, Pos2, pos2};
use egui_kittest::Harness;
use serde_json::json;

fn harness() -> (Harness<'static, EffectcraftApp>, u64) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "duration": 4})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "Red", "color": "#c04040"})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [lid]})).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.state_mut().show_panel(PanelKind::EffectsPresets);
    h.run_steps(4);
    (h, lid)
}

fn center(h: &Harness<'_, EffectcraftApp>, id: &str) -> Pos2 {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0)
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let p = center(h, id);
    h.input_mut().events.push(Event::PointerMoved(p));
    h.step();
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerButton { pos: p, button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn listed(h: &Harness<'_, EffectcraftApp>, id: &str) -> bool {
    h.state().auto.find(&format!("effects.item.{id}")).is_some()
}

#[test]
fn the_effects_page_opens_on_essentials_and_all_effects_shows_the_rest() {
    let (mut h, _) = harness();
    assert!(!h.state().ui.effects_view.all, "Essentials is the default");
    assert!(h.state().auto.find("effects.view.essentials").is_some() && h.state().auto.find("effects.view.all").is_some());
    for group in ["Color", "Keying", "Matte & Text", "Audio"] {
        assert!(h.state().auto.find(&format!("effects.category.{group}")).is_some(), "the {group} group");
    }
    assert!(h.state().auto.find("effects.category.Channel").is_none(), "no plain categories in Essentials");
    h.state_mut().ui.effects_open.insert("Blur & Sharpen".into());
    h.run_steps(3);
    assert!(listed(&h, "ec.blur.gaussian"), "Gaussian Blur is essential");
    assert!(!listed(&h, "ec.blur.channel"), "Channel Blur is not");
    click(&mut h, "effects.view.all");
    assert!(h.state().ui.effects_view.all);
    assert!(listed(&h, "ec.blur.channel"), "All effects lists the whole category");
    click(&mut h, "effects.view.essentials");
    assert!(!h.state().ui.effects_view.all);
}

#[test]
fn a_search_covers_every_effect_but_never_a_hidden_one() {
    let (mut h, _) = harness();
    h.state_mut().ui.effects_search = "channel blur".into();
    h.run_steps(3);
    assert!(listed(&h, "ec.blur.channel"), "searching from Essentials finds any effect");
    h.state_mut().ui.effects_search = "roto".into();
    h.run_steps(3);
    assert!(!listed(&h, "ec.matte.rotobrush"), "Roto Brush is hidden (Remove Background replaces it)");
    h.state_mut().ui.effects_search = "outline".into();
    h.run_steps(3);
    assert!(listed(&h, "ec.stylize.outline"), "the Outline effect (was the Stroke layer style)");
}

#[test]
fn a_filter_tile_adds_the_filter_to_the_selected_clip() {
    let (mut h, lid) = harness();
    click(&mut h, "page.filters");
    assert!(h.state().auto.find("filters.tile.warm").is_some(), "the Filters grid");
    assert_eq!(h.state().auto.query("filters.tile.").len(), effectcraft_engine::effects::filters::FILTERS.len());
    click(&mut h, "filters.tile.warm");
    let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(lid)).unwrap().clone();
    let fx: Vec<_> = l.effects().unwrap().groups().map(|g| (g.match_id.clone(), g.name.clone())).collect();
    assert_eq!(fx, [("ec.utility.applylut".to_string(), "Warm".to_string())]);
    let lut = h.state_mut().session.execute("prop.get", json!({"layer": lid, "path": "effects/#1/lut"})).unwrap();
    assert_eq!(lut["value"], json!("filter:warm"));
    h.state_mut().session.execute("edit.undo", json!({})).unwrap();
    let l = h.state().session.active_comp().unwrap().layer(effectcraft_engine::project::LayerId(lid)).unwrap().clone();
    assert_eq!(l.effects().map_or(0, |fx| fx.groups().count()), 0, "one undo step");
}

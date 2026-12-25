//! What is left of the Look browser. `Look ▾`
//! shows in the header of an effect that has looks and only there, and clicking it neither
//! selects the effect nor drags it; its list runs `effect.applyLook` on that effect; the header
//! menu's `Look ▸` runs a look; the signature effects' looks left the app. The looks are the EQ's
//! built-in presets (`ec.audio.eq/<slug>`). Nothing here renders (no `h.render()`).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::config::MemoryConfig;
use effectcraft_engine::effects::audio_eq;
use effectcraft_engine::project::LayerId;
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, PointerButton, Pos2, Rect, pos2, vec2};
use egui_kittest::{Harness, kittest::Queryable as _};
use serde_json::{Value, json};

const TINT: &str = "ec.color.tint";
const ROLLOFF: &str = "ec.audio.eq/voice-low-rolloff";
const PRESENCE: &str = "ec.audio.eq/voice-presence";

/// A comp with a solid carrying `effects`, selected (the layer and, last, the first effect).
fn session(effects: &[&str]) -> (Session, u64, Vec<u64>) {
    let mut s = Session { config: Some(Arc::new(MemoryConfig::default())), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 30, "duration": 4})).unwrap();
    let lid = s.execute("layer.newSolid", json!({"name": "Voice", "color": "#406080"})).unwrap()["layer"].as_u64().unwrap();
    let uids: Vec<u64> =
        effects.iter().map(|e| s.execute("effect.apply", json!({"layer": lid, "effect": e})).unwrap()["effects"][0].as_u64().unwrap()).collect();
    s.state.selected_layers = vec![LayerId(lid)];
    s.state.selected_props = uids.first().map(|u| vec![(LayerId(lid), *u)]).unwrap_or_default();
    (s, lid, uids)
}

/// Effect Controls maximized over `s`.
fn controls(s: Session) -> Harness<'static, EffectcraftApp> {
    let mut app = EffectcraftApp::new(s);
    app.ui.start_screen = false;
    app.show_panel(PanelKind::EffectControls);
    app.ui.maximized = Some(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(1400.0, 1000.0)).build_eframe(|_| app);
    h.run_steps(4);
    h
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<Rect> {
    h.state().auto.find(id).map(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])))
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    find(h, id).unwrap_or_else(|| panic!("no {id} on screen"))
}

fn click<S>(h: &mut Harness<'_, S>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn right_click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    for pressed in [true, false] {
        h.input_mut().events.push(Event::PointerMoved(at));
        h.input_mut().events.push(Event::PointerButton { pos: at, button: PointerButton::Secondary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    h.run_steps(3);
}

fn eq_groups(h: &Harness<'_, EffectcraftApp>, lid: u64) -> Vec<Value> {
    let layer = h.state().session.active_comp().unwrap().layer(LayerId(lid)).unwrap().clone();
    layer.effects().unwrap().groups().filter(|g| g.match_id == audio_eq::ID).map(|g| serde_json::to_value(g).unwrap()).collect()
}

/// The EQ's `Look ▾` clicked: its list is open.
fn open_popup(h: &mut Harness<'_, EffectcraftApp>, uid: u64) {
    let at = rect(h, &format!("effectControls.effect.{uid}.look")).center();
    click(h, at);
    assert!(find(h, &format!("looks.tile.{ROLLOFF}")).is_some(), "the list is open");
}

#[test]
fn the_button_shows_only_for_effects_with_looks() {
    let (s, _, uids) = session(&[audio_eq::ID, TINT]);
    let h = controls(s);
    assert!(find(&h, &format!("effectControls.effect.{}.look", uids[0])).is_some(), "the EQ has looks");
    assert!(find(&h, &format!("effectControls.effect.{}.look", uids[1])).is_none(), "Tint has none");
    // Left of Reset, clear of About.
    let look = rect(&h, &format!("effectControls.effect.{}.look", uids[0]));
    let reset = rect(&h, &format!("effectControls.effect.{}.reset", uids[0]));
    assert!(look.max.x <= reset.min.x, "{look:?} is left of {reset:?}");
}

#[test]
fn clicking_the_button_leaves_the_selection_alone() {
    let (mut s, lid, uids) = session(&[audio_eq::ID, TINT]);
    s.state.selected_props = vec![(LayerId(lid), uids[1])];
    let mut h = controls(s);
    open_popup(&mut h, uids[0]);
    assert_eq!(h.state().session.state.selected_props, vec![(LayerId(lid), uids[1])], "Tint is still the selected effect");
}

#[test]
fn renaming_an_effect_with_looks_keeps_the_field_left_of_the_button() {
    let (s, _, uids) = session(&[audio_eq::ID, TINT]);
    let mut h = controls(s);
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::panels::effect_controls::start_rename(&ctx, uids[0], "EQ");
    h.run_steps(3);
    let look = rect(&h, &format!("effectControls.effect.{}.look", uids[0]));
    let reset = rect(&h, &format!("effectControls.effect.{}.reset", uids[0]));
    let field = rect(&h, &format!("effectControls.effect.{}.nameEdit", uids[0]));
    assert!(field.max.x <= look.min.x, "the whole field {field:?} is left of {look:?}");
    assert!(field.max.x < reset.min.x - 50.0, "and well clear of Reset {reset:?}");
}

#[test]
fn a_tile_applies_the_look_to_that_effect() {
    let (s, lid, uids) = session(&[audio_eq::ID]);
    let mut h = controls(s);
    let before = eq_groups(&h, lid);
    let undo = h.state().session.history.undo.len();
    open_popup(&mut h, uids[0]);
    let at = rect(&h, &format!("looks.tile.{ROLLOFF}")).center();
    click(&mut h, at);
    let after = eq_groups(&h, lid);
    assert_eq!(after.len(), 1, "no second EQ");
    assert_ne!(after, before, "the EQ's settings changed");
    assert_eq!(h.state().session.history.undo.len(), undo + 1, "one undo step");
    assert!(
        h.state().session.history.undo.last().is_some_and(|u| u.0.starts_with("Apply Look")),
        "{:?}",
        h.state().session.history.undo.last().map(|u| u.0.clone())
    );
    let recent = h.state_mut().session.execute("looks.list", json!({})).unwrap()["recent"][0].clone();
    assert_eq!(recent, json!(ROLLOFF), "it is the most recent look");
    assert!(find(&h, &format!("looks.tile.{ROLLOFF}")).is_none(), "the list closed");
    assert!(find(&h, &format!("looks.tile.{PRESENCE}")).is_none());
}

#[test]
fn the_header_menu_runs_a_look() {
    let (s, lid, uids) = session(&[audio_eq::ID]);
    let last = audio_eq::PRESETS.last().expect("the EQ has presets");
    let id = format!("{}/{}", audio_eq::ID, effectcraft_engine::looks::slug(last.id));
    let mut h = controls(s);
    let header = rect(&h, &format!("effectControls.effect.{}", uids[0]));
    right_click(&mut h, pos2(header.min.x + 70.0, header.center().y));
    // A sub-menu button reads "Look ⏵" (egui adds the arrow to the label).
    h.get_by_label_contains("Look").click();
    h.run_steps(3);
    let before = eq_groups(&h, lid);
    h.get_by_label(last.name).click();
    h.run_steps(4);
    assert_ne!(eq_groups(&h, lid), before, "the look was applied");
    let recent = h.state_mut().session.execute("looks.list", json!({})).unwrap()["recent"][0].clone();
    assert_eq!(recent, json!(id), "effect.applyLook ran with the look");
}

const GLOW: &str = "ec.stylize.radiantglow";
const FLICKER: &str = "ec.stylize.flicker";
const BOKEH: &str = "ec.blur.bokeh";

/// Hollistic: the signature effects' looks left the app with the Look browser, so their
/// headers have no `Look ▾`.
#[test]
fn the_signature_effects_have_no_looks_any_more() {
    let (mut s, _, uids) = session(&[GLOW, FLICKER, BOKEH]);
    for effect in [GLOW, FLICKER, BOKEH] {
        let list = s.execute("looks.list", json!({"effect": effect})).unwrap();
        assert_eq!(list["looks"].as_array().map(Vec::len), Some(0), "{effect}: {list}");
    }
    let h = controls(s);
    for uid in uids {
        assert!(find(&h, &format!("effectControls.effect.{uid}.look")).is_none(), "effect {uid} shows Look");
    }
}

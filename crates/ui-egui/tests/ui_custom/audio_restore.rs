//! The restoration headers in Effect Controls (egui_kittest): Noise Reduction's Get
//! Noise Profile stores a profile in one undo step (the hint goes), Hum Removal's Detect sets the
//! fundamental. Nothing here renders.

use std::f64::consts::TAU;
use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::effects::audio_restore::{HUM_ID, NOISE_ID, PROFILE};
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerId, Value};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::{Event, Modifiers, PointerButton, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// A 60 Hz hum with a little hiss.
struct Hum;

impl FootageSource for Hum {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let v = 0.1 * (TAU * 60.0 * j as f64 / f64::from(rate)).sin() + 0.001 * (((j * 7919) % 1013) as f64 / 506.0 - 1.0);
                    [v as f32; 2]
                })
                .collect(),
        )
    }
}

fn setup(effect: &str, path: &str) -> (Harness<'static, EffectcraftApp>, LayerId, u64) {
    let mut s = Session { footage: Arc::new(Hum), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 25, "duration": 3})).unwrap();
    let f = Footage {
        path: path.into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(3.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Voice", effectcraft_engine::color::Label::SeaFoam, None, ItemKind::Footage(f));
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let uid = s.execute("effect.apply", json!({"layers": [lid.0], "effect": effect})).unwrap()["effects"][0].as_u64().unwrap();
    s.state.selected_layers = vec![lid];
    s.state.selected_props = vec![(lid, uid)];
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    app.ui.maximized = Some(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).build_eframe(|_| app);
    h.run_steps(3);
    (h, lid, uid)
}

fn find(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<Rect> {
    h.state()
        .auto
        .previous
        .iter()
        .chain(h.state().auto.elements.iter())
        .find(|e| e.id == id)
        .map(|e| Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = find(h, id).unwrap_or_else(|| panic!("no {id}")).center();
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.event(Event::PointerButton { pos: at, button: PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

fn value(h: &Harness<'_, EffectcraftApp>, lid: LayerId, uid: u64, prop: &str) -> Value {
    let l = h.state().session.active_comp().unwrap().layer(lid).unwrap().clone();
    l.effects().unwrap().groups().find(|g| g.uid == uid).unwrap().get(prop).unwrap().value.clone()
}

#[test]
fn get_noise_profile_stores_a_profile_in_one_step() {
    let (mut h, lid, uid) = setup(NOISE_ID, "ui-restore-noise-1400.wav");
    assert!(find(&h, &format!("effectControls.noise.{uid}.hint")).is_some(), "the hint shows before a profile");
    assert!(find(&h, &format!("effectControls.audioCache.{uid}.status")).is_some(), "the cached status line is under the button");
    let undo = h.state().session.history.undo.len();
    click(&mut h, &format!("effectControls.noise.{uid}.profile"));
    assert!(matches!(value(&h, lid, uid, PROFILE), Value::Str(s) if s.contains("\"db\"")), "a profile");
    assert_eq!(h.state().session.history.undo.len(), undo + 1);
    h.state_mut().auto.previous.clear();
    h.run_steps(2);
    assert!(find(&h, &format!("effectControls.noise.{uid}.hint")).is_none(), "the hint goes");
}

#[test]
fn detect_sets_the_hum_fundamental() {
    let (mut h, lid, uid) = setup(HUM_ID, "ui-restore-hum-1400.wav");
    assert_eq!(value(&h, lid, uid, "fundamental"), Value::Enum(0));
    click(&mut h, &format!("effectControls.hum.{uid}.detect"));
    assert_eq!(value(&h, lid, uid, "fundamental"), Value::Enum(1), "60 Hz");
}

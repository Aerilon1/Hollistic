//! A cached audio effect in Effect Controls: its header shows "Processing audio…"
//! until the background build job (started by `audio_cache_ui::watch`) has filled the cache, then
//! "Ready" (egui_kittest). Nothing here renders.

use std::sync::Arc;
use std::time::{Duration, Instant};

use effectcraft_engine::Session;
use effectcraft_engine::effects::audio_rack::RackEffect;
use effectcraft_engine::effects::audio_rack::cached::{TEST_CACHED, install_test_effects};
use effectcraft_engine::project::build::Ids;
use effectcraft_engine::project::{Footage, FootageKind, ItemId, ItemKind, LayerId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use effectcraft_ui_egui::dock::PanelKind;
use egui::vec2;
use egui_kittest::Harness;
use serde_json::json;

/// A quiet ramp of audio.
struct Ramp;

impl FootageSource for Ramp {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        Some((0..frames as i64).flat_map(|i| [((j0 + i) % 200) as f32 / 1000.0; 2]).collect())
    }
}

fn status(h: &Harness<'_, EffectcraftApp>, uid: u64) -> Option<String> {
    let id = format!("effectControls.audioCache.{uid}.status");
    h.state().auto.previous.iter().chain(h.state().auto.elements.iter()).find(|e| e.id == id).map(|e| e.label.clone())
}

#[test]
fn applying_a_cached_effect_shows_processing_then_ready() {
    install_test_effects();
    let mut s = Session { footage: Arc::new(Ramp), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 320, "height": 180, "frameRate": 25, "duration": 3})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let f = Footage {
        path: "ui-audio-cache-1390.wav".into(),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(3.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Voice", effectcraft_engine::color::Label::SeaFoam, None, ItemKind::Footage(f));
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let spec = TEST_CACHED.spec();
    let p = Arc::make_mut(&mut s.project);
    let mut next = p.next_id;
    let g = effectcraft_engine::effects::instantiate(&spec, &mut Ids(&mut next), spec.name, [320.0, 180.0]);
    p.next_id = next;
    let uid = g.uid;
    p.comp_mut(cid).unwrap().layer_mut(lid).unwrap().props.sub_mut("effects").unwrap().children.push(g.into());
    s.bump();
    s.state.selected_layers = vec![lid];
    s.state.selected_props = vec![(lid, uid)];
    let mut app = EffectcraftApp::new(s);
    app.show_panel(PanelKind::EffectControls);
    app.ui.maximized = Some(PanelKind::EffectControls);
    let mut h = Harness::builder().with_size(vec2(1200.0, 800.0)).build_eframe(|_| app);
    h.run_steps(2);
    let first = status(&h, uid).expect("the status line");
    assert!(first.starts_with("Processing audio") || first == "Ready", "{first}");
    let t0 = Instant::now();
    let mut seen_processing = first.starts_with("Processing audio");
    loop {
        h.run_steps(1);
        let now = status(&h, uid).unwrap_or_default();
        seen_processing |= now.starts_with("Processing audio");
        if now == "Ready" {
            break;
        }
        assert!(t0.elapsed() < Duration::from_secs(60), "still {now}");
        std::thread::sleep(Duration::from_millis(30));
    }
    assert!(seen_processing, "it said Processing before Ready");
}

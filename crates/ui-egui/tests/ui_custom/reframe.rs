//! Auto Reframe's Effect Controls header — the status after Layer ▸ Auto Reframe, and
//! Bake / Un-bake from its button (egui_kittest).

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const W: u32 = 160;
const H: u32 = 90;

/// A bright square walking left to right.
struct Walk;
impl FootageSource for Walk {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let s = t.seconds();
        let x = (0.2 + 0.6 * (s / 4.0).clamp(0.0, 1.0)) * W as f64;
        let mut img = Image::new(W, H);
        for (i, p) in img.data.iter_mut().enumerate() {
            let (px, py) = ((i % W as usize) as f64, (i / W as usize) as f64);
            let v = if (px - x).abs() < 8.0 && (py - 30.0).abs() < 8.0 { 0.95 } else { 0.1 };
            *p = [v, v, v, 1.0];
        }
        Some(Arc::new(img))
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: W,
            height: H,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(5.0),
            has_video: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn click(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    let at = pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0);
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(3);
}

#[test]
fn effect_controls_bakes_and_unbakes_auto_reframe() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Vertical", "width": 180, "height": 320, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/reframe-walk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let r = s.execute("layer.autoReframe", json!({"layers": [clip], "wait": true})).unwrap();
    let uid = r["reframed"][0]["effect"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [clip]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "effectControls"})).unwrap();
    h.run_steps(4);
    // No face model loaded: the header offers Track Face's.
    assert!(h.state().auto.find(&format!("effectControls.reframe.{uid}.faceModel")).is_some());
    let bake = format!("effectControls.reframe.{uid}.bake");
    assert_eq!(h.state().auto.find(&bake).map(|e| e.label.clone()).as_deref(), Some("Bake to Keyframes"));
    click(&mut h, &bake);
    let anchor_keys = |h: &Harness<'_, EffectcraftApp>| {
        let c = h.state().session.active_comp().unwrap();
        c.layers.iter().find(|l| l.id.0 == clip).unwrap().props.prop("transform/anchor").unwrap().keys.len()
    };
    assert!(anchor_keys(&h) >= 2, "baked: {}", h.state().ui.status);
    assert_eq!(h.state().auto.find(&bake).map(|e| e.label.clone()).as_deref(), Some("Un-bake"));
    click(&mut h, &bake);
    assert_eq!(anchor_keys(&h), 0);
}

/// The header's Analyze button analyses an effect added without its analysis; the
/// Bake button appears once the analysis is in.
#[test]
fn effect_controls_analyze_button_analyses() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Vertical", "width": 180, "height": 320, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/reframe-analyze.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let r = s.execute("layer.autoReframe", json!({"layers": [clip], "analyze": false})).unwrap();
    let uid = r["reframed"][0]["effect"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [clip]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "window.panel", json!({"panel": "effectControls"})).unwrap();
    h.run_steps(4);
    let bake = format!("effectControls.reframe.{uid}.bake");
    assert!(h.state().auto.find(&bake).is_none(), "nothing to bake yet");
    click(&mut h, &format!("effectControls.reframe.{uid}.analyze"));
    h.state_mut().session.wait_jobs();
    h.run_steps(4);
    let info = h.state_mut().session.execute("reframe.info", json!({"layer": clip})).unwrap();
    assert_eq!(info["analyzed"], true, "{info}");
    assert!(info["frames"].as_u64().unwrap() > 50, "{info}");
    assert_eq!(h.state().auto.find(&bake).map(|e| e.label.clone()).as_deref(), Some("Bake to Keyframes"));
}

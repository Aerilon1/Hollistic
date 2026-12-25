//! Layer ▸ Detect Objects… and Layer ▸ Add Markers per Detected Class through their
//! forms (egui_kittest): the menu rows open the forms; OK runs the detection in the background (a
//! stand-in detector), the AI Object Detection effect lands on the layer with the boxes (one undo
//! step), and the markers form adds a marker per class. Settings ▸ Roto Brush lists the Animation
//! matte as an AI runtime model; AI Add-ons ▸ Details for experts lists the matte and detection families.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::effects::ai_detect::{self, DETECT_ID, Detector, Obj};
use effectcraft_engine::project::{Footage, FootageKind, GroupKind, ItemId, ItemKind, LayerSource, build};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const W: u32 = 32;
const H: u32 = 18;

struct Grey;
impl FootageSource for Grey {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        let mut img = Image::new(W, H);
        for p in img.data.iter_mut() {
            *p = [0.4, 0.4, 0.4, 1.0];
        }
        Some(Arc::new(img))
    }
}

/// A cat in the middle of every frame.
struct Fake;
impl Detector for Fake {
    fn detect(&self, _: &str, _: f32, frames: &[&Image]) -> Option<Vec<Vec<Obj>>> {
        Some(frames.iter().map(|_| vec![Obj { c: 15, s: 0.9, b: [0.3, 0.2, 0.7, 0.8] }]).collect())
    }
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Rect {
    let e = h.state().auto.find(id).unwrap_or_else(|| panic!("no {id}")).clone();
    Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3]))
}

fn click(h: &mut Harness<'_, EffectcraftApp>, at: Pos2) {
    h.event(Event::PointerMoved(at));
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    h.event(Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    h.run_steps(2);
}

#[test]
fn detect_objects_and_markers_through_their_forms() {
    let _turn = crate::common::turn();
    ai_detect::set_detector(Some(Arc::new(Fake)));
    let mut s = Session { footage: Arc::new(Grey), ..Default::default() };
    s.execute("comp.new", json!({"name": "Detect", "width": W, "height": H, "frameRate": 10, "duration": 1})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let clip = s
        .edit("clip", None, |p, _| {
            let f = Footage {
                path: "clip.mov".into(),
                kind: FootageKind::Video,
                width: W,
                height: H,
                frame_rate: FrameRate::new(10, 1),
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("clip", effectcraft_engine::color::Label::Aqua, None, ItemKind::Footage(f));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (W, H), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    // The menu rows exist under AI (lite §6).
    let rows: Vec<(Vec<String>, String)> = effectcraft_engine::menus::entries().into_iter().map(|(p, e)| (p, e.command.clone())).collect();
    for c in ["detect.run", "detect.addMarkers"] {
        assert!(rows.iter().any(|(p, e)| e == c && p.first().map(String::as_str) == Some("AI")), "{c} under AI");
    }
    // AI ▸ Detect Objects… without parameters: the form.
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "detect.run", json!({})).unwrap();
    h.run_steps(6);
    // A picture of the form for a look at the layout: `DETECT_SNAPSHOT=<png>`.
    if let Some(out) = std::env::var_os("DETECT_SNAPSHOT") {
        h.render().expect("render").save(std::path::PathBuf::from(out)).unwrap();
    }
    for id in ["form.field.model", "form.field.confidence", "form.field.range", "form.field.maxRate", "form.ok"] {
        assert!(h.state().auto.find(id).is_some(), "{id} / {}", h.state().ui.status);
    }
    let steps = h.state().session.history.undo.len();
    let at = rect(&h, "form.ok").center();
    click(&mut h, at);
    for _ in 0..400 {
        h.state_mut().session.poll_jobs();
        h.step();
        if h.state().session.history.undo.len() > steps {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step: {}", h.state().ui.status);
    let has_effect = |h: &Harness<'_, EffectcraftApp>| {
        h.state()
            .session
            .project
            .comp(cid)
            .unwrap()
            .layer(clip)
            .unwrap()
            .effects()
            .is_some_and(|f| f.groups().any(|g| matches!(&g.kind, GroupKind::Effect { effect } if effect == DETECT_ID)))
    };
    assert!(has_effect(&h));
    let info = h.state_mut().session.execute("detect.info", json!({})).unwrap();
    assert_eq!((info["frames"].as_u64(), info["framesWithClass"]["cat"].as_u64()), (Some(10), Some(10)), "{info}");
    // Layer ▸ Add Markers per Detected Class: its form, then one marker for the cat.
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "detect.addMarkers", json!({})).unwrap();
    h.run_steps(6);
    for id in ["form.field.minScore", "form.field.gap", "form.ok"] {
        assert!(h.state().auto.find(id).is_some(), "{id} / {}", h.state().ui.status);
    }
    let at = rect(&h, "form.ok").center();
    click(&mut h, at);
    h.run_steps(4);
    let m = h.state().session.project.comp(cid).unwrap().layer(clip).unwrap().markers.clone();
    assert_eq!(m.len(), 1, "{}", h.state().ui.status);
    assert_eq!(m[0].comment, "Detected: cat");
    // Undo the markers, then the detection: the effect goes.
    assert!(h.state_mut().session.undo());
    assert!(h.state_mut().session.undo());
    assert!(!has_effect(&h));
    // Both effects are listed in the AI category.
    assert!(effectcraft_engine::effects::find(DETECT_ID).is_some_and(|s| s.category == "AI"));
    assert!(effectcraft_engine::effects::find(effectcraft_engine::effects::ai_matte::MATTE_ID).is_some_and(|s| s.category == "AI"));
    ai_detect::set_detector(None);
}

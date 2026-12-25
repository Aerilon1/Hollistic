//! Edit ▸ Clean Up ▸ Auto Clip driven through its dialog (egui_kittest): the
//! analysis runs, the list shows the cuts with their pictures, a click seeks, Apply splits the
//! clip in one undo step.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const W: u32 = 128;
const H: u32 = 72;

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: W,
            height: H,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(6.0),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Two shots: stripes panning right for 3 s, then a checkerboard in other colours panning left.
struct Shots;
impl FootageSource for Shots {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let s = t.seconds();
        let i = (s * 30.0).round() as f32;
        let mut img = Image::new(W, H);
        for y in 0..H {
            for x in 0..W {
                let c = if s < 3.0 {
                    let v = 0.5 + 0.4 * ((x as f32 + i * 2.0) * 0.15).sin() * (y as f32 * 0.11).cos();
                    [v, v * 0.6, 0.2]
                } else {
                    let fx = x as f32 - i * 3.0;
                    let v = if ((fx / 12.0).floor() as i32 + (y / 12) as i32) % 2 == 0 { 0.85 } else { 0.15 };
                    [0.1, v * 0.8, v]
                };
                img.set(x, y, [c[0], c[1], c[2], 1.0]);
            }
        }
        Some(Arc::new(img))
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

fn label(h: &Harness<'_, EffectcraftApp>, id: &str) -> String {
    h.state().auto.find(id).map(|e| e.label.clone()).unwrap_or_default()
}

#[test]
fn auto_clip_dialog_lists_the_cuts_and_applies() {
    let _turn = crate::common::turn();
    let mut s = Session { footage: Arc::new(Shots), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": W, "height": H, "frameRate": 30, "duration": 20})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/autoclip-shots.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    // The footage file doesn't exist: dismiss the missing-footage notice.
    h.state_mut().dialog = None;
    h.run_steps(2);
    // Edit ▸ Clean Up ▸ Auto Clip… (the menu row's command).
    h.state_mut().session.execute("edit.autoClipDialog", json!({})).unwrap();
    h.run_steps(2);
    assert!(h.state().auto.find("autoclip.method").is_some(), "the dialog is open: {}", h.state().ui.status);
    // The analysis runs in the background; the list follows.
    let mut status = String::new();
    for _ in 0..400 {
        h.state_mut().session.poll_jobs();
        h.step();
        status = label(&h, "autoclip.status");
        if status.contains("cut") && !status.starts_with("Finding") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(status, "1 cut in 180 frames", "app status `{}`", h.state().ui.status);
    h.run_steps(2);
    // The cut at 3 s, with its pictures; a click puts the playhead there.
    assert_eq!(label(&h, "autoclip.cut.0"), "0:03.00");
    assert!(h.state().auto.find("autoclip.cut.1").is_none());
    // A picture of the dialog for a look at the layout: `AUTOCLIP_SNAPSHOT=<png>`.
    if let Some(out) = std::env::var_os("AUTOCLIP_SNAPSHOT") {
        let img = h.render().expect("render");
        img.save(std::path::PathBuf::from(out)).unwrap();
    }
    let at = rect(&h, "autoclip.cut.0").center();
    click(&mut h, at);
    assert_eq!(h.state().session.time(), Tick::from_seconds_f64(3.0));
    // Apply: the clip is split there, one undo step; the dialog closes.
    let steps = h.state().session.history.undo.len();
    let at = rect(&h, "autoclip.ok").center();
    click(&mut h, at);
    let c = h.state().session.active_comp().unwrap();
    let mut spans: Vec<(f64, f64)> =
        c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).map(|l| (l.in_point.seconds(), l.out_point.seconds())).collect();
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(spans.len(), 2, "{spans:?} / {}", h.state().ui.status);
    assert!((spans[0].1 - 3.0).abs() < 1e-6 && (spans[1].0 - 3.0).abs() < 1e-6, "{spans:?}");
    assert_eq!(h.state().session.history.undo.len(), steps + 1);
    h.run_steps(2);
    assert!(h.state().auto.find("autoclip.ok").is_none(), "the dialog closes after Apply");
}

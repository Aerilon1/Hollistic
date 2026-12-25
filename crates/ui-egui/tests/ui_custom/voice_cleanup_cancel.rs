//! Hollistic: Clean Up Voice's Cancel acts on the press. A click whose press and release
//! landed on different spots (the window had changed size between two stages, so the button had
//! moved) was lost, and the job ran on until a second click.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

/// Reads wait once this is set, so the job is still running when Cancel goes (the dialog's own
/// measuring, before, runs at full speed).
static SLOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A voice that is slow to read once [`SLOW`] is set.
struct SlowVoice;
impl FootageSource for SlowVoice {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        if SLOW.load(std::sync::atomic::Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let first = (t.seconds() * f64::from(rate)) as i64;
        Some((0..frames as i64).flat_map(|i| [0.05 * ((first + i) as f32 * 0.02).sin(); 2]).collect())
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(600.0),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

fn rect(h: &Harness<'_, EffectcraftApp>, id: &str) -> Option<Rect> {
    let e = h.state().auto.find(id)?.clone();
    Some(Rect::from_min_size(pos2(e.rect[0], e.rect[1]), vec2(e.rect[2], e.rect[3])))
}

fn running(h: &Harness<'_, EffectcraftApp>) -> bool {
    h.state().session.jobs().into_iter().any(|j| j.running && j.kind == effectcraft_engine::commands::voice_cleanup::JOB_KIND)
}

#[test]
fn cancel_acts_on_the_press() {
    let _turn = crate::common::turn();
    let mut s = Session { footage: Arc::new(SlowVoice), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 700})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/v/long voice.wav"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap();
    s.execute("layer.select", json!({"layers": [clip]})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 900.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(3);
    let _ = h.state_mut().session.execute("audio.cleanUpVoiceDialog", json!({}));
    h.run_steps(3);
    // The dialog measures the clip first (Clean Up waits for it).
    for _ in 0..1000 {
        h.step();
        if h.state().session.jobs().into_iter().all(|j| !j.running) {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    h.run_steps(3);
    SLOW.store(true, std::sync::atomic::Ordering::Relaxed);
    let ok = rect(&h, "dialog.cleanUpVoice.ok").expect("the dialog is open");
    h.event(Event::PointerMoved(ok.center()));
    h.step();
    for pressed in [true, false] {
        h.event(Event::PointerButton { pos: ok.center(), button: egui::PointerButton::Primary, pressed, modifiers: Modifiers::NONE });
        h.step();
    }
    let mut stop = None;
    for _ in 0..300 {
        h.step();
        stop = rect(&h, "dialog.cleanUpVoice.stop");
        if stop.is_some() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let jobs: Vec<String> = h.state().session.jobs().into_iter().map(|j| format!("{} {} {}", j.kind, j.running, j.message)).collect();
    let stop = stop.unwrap_or_else(|| panic!("Cancel is shown while it runs: {jobs:?} / {}", h.state().ui.status));
    assert!(running(&h), "the job runs: {jobs:?}");
    // Only the press: the release lands elsewhere (the button moved).
    h.event(Event::PointerMoved(stop.center()));
    h.step();
    h.event(Event::PointerButton { pos: stop.center(), button: egui::PointerButton::Primary, pressed: true, modifiers: Modifiers::NONE });
    h.step();
    let away = stop.center() + vec2(0.0, 200.0);
    h.event(Event::PointerMoved(away));
    h.event(Event::PointerButton { pos: away, button: egui::PointerButton::Primary, pressed: false, modifiers: Modifiers::NONE });
    let mut stopped = false;
    for _ in 0..300 {
        h.step();
        if !running(&h) {
            stopped = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    SLOW.store(false, std::sync::atomic::Ordering::Relaxed);
    assert!(stopped, "one press on Cancel stops the job");
}

//! Hollistic: Record Voice-Over through the Edit timeline's toolbar and its dialog, with a
//! synthetic microphone (egui_kittest): Record, the meter and the time run, Stop places the take
//! at the playhead and selected, and "Clean Up Voice…" opens that dialog on it.

use std::path::Path;
use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::commands::voice_record::{rec, set_session_mic};
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

struct Tone;
impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, _: Tick, frames: usize, _: u32) -> Option<Vec<f32>> {
        Some((0..frames).flat_map(|i| [0.1 * (i as f32 * 0.05).sin(); 2]).collect())
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (rate, bits, data, _) = rec::inspect(Path::new(path)).map_err(|e| e.to_string())?;
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Audio,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(data as f64 / f64::from(bits / 8) / f64::from(rate.max(1))),
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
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

fn click_id(h: &mut Harness<'_, EffectcraftApp>, id: &str) {
    let at = rect(h, id).center();
    click(h, at);
}

#[test]
fn record_a_take_place_it_and_clean_it_up() {
    let dir = std::env::temp_dir().join(format!("hollistic-ui-vo-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = Session { footage: Arc::new(Tone), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    s.path = Some(dir.join("Film.ecproj").to_string_lossy().to_string());
    s.execute("time.set", json!({"time": 2.0})).unwrap();
    let mut mic = rec::SyntheticMic::new(rec::SyntheticMic::sine_then_silence(0.3, 0.4, 48_000), 48_000);
    (mic.realtime, mic.then_silence) = (true, true);
    set_session_mic(&s, Arc::new(mic));
    let mut h = Harness::builder().with_size(vec2(1900.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    click_id(&mut h, "edit.toolbar.recordVoice");
    assert!(h.state().auto.find("dialog.recordVoice.device").is_some(), "the dialog is open");
    // No count-in, no playback (the test has no output device).
    click_id(&mut h, "dialog.recordVoice.countIn");
    click_id(&mut h, "dialog.recordVoice.playAlong");
    click_id(&mut h, "dialog.recordVoice.record");
    let mut seconds = 0.0;
    for _ in 0..300 {
        h.step();
        let t = h.state().auto.find("dialog.recordVoice.time").map(|e| e.label.clone()).unwrap_or_default();
        seconds = t.rsplit(':').next().and_then(|x| x.parse::<f64>().ok()).unwrap_or(0.0);
        if seconds >= 0.6 {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(seconds >= 0.6, "the time runs: {seconds}");
    assert!(h.state().auto.find("dialog.recordVoice.meter").is_some());
    click_id(&mut h, "dialog.recordVoice.stop");
    h.run_steps(2);
    let status = h.state().auto.find("dialog.recordVoice.status").map(|e| e.label.clone()).unwrap_or_default();
    assert!(status.starts_with("Voice-over added"), "{status} / {}", h.state().ui.status);
    // At the playhead where recording started, selected, one undo step.
    let sel = h.state().session.state.selected_layers.clone();
    assert_eq!(sel.len(), 1);
    let l = h.state().session.active_comp().unwrap().layer(sel[0]).unwrap().clone();
    assert_eq!(l.in_point, Tick::from_seconds_f64(2.0));
    assert!(dir.join("Voice-overs").join("Voice-over 1.wav").is_file());
    // Clean Up Voice… opens on the new clip.
    click_id(&mut h, "dialog.recordVoice.cleanUp");
    h.run_steps(3);
    assert!(h.state().auto.find("dialog.cleanUpVoice.ok").is_some() || h.state().auto.find("dialog.cleanUpVoice.recommended").is_some());
    assert!(h.state().auto.find("dialog.recordVoice.record").is_none(), "the recorder closed");
    let _ = std::fs::remove_dir_all(&dir);
}

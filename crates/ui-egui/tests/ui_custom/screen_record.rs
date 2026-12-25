//! Hollistic: File ▸ Record ▸ Screen… through the Edit timeline's toolbar and the recorder
//! dialog, with the synthetic capture and microphone (egui_kittest): Record, the time and the
//! Stop window while it records, Stop places the MP4 at the playhead, and the webcam mode.

use std::sync::Arc;

use effectcraft_engine::commands::screen_record::set_session_capture;
use effectcraft_engine::commands::voice_record::{rec, set_session_mic};
use effectcraft_host::recorder::SyntheticCapture;
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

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
fn record_the_screen_from_the_toolbar_and_place_it() {
    let dir = std::env::temp_dir().join(format!("hollistic-ui-rec-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut s = effectcraft_host::session();
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    s.path = Some(dir.join("Film.ecproj").to_string_lossy().to_string());
    s.execute("time.set", json!({"time": 1.0})).unwrap();
    set_session_capture(&s, Arc::new(SyntheticCapture { width: 160, height: 90, fail_after: None }));
    let mut mic = rec::SyntheticMic::new(rec::SyntheticMic::sine_then_silence(0.3, 0.4, 48_000), 48_000);
    (mic.realtime, mic.then_silence) = (true, true);
    set_session_mic(&s, Arc::new(mic));
    let mut h = Harness::builder().with_size(vec2(1900.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    // The toolbar button may sit in the "..." menu; the menu command opens the same dialog.
    if h.state().auto.find("edit.toolbar.recordScreen").is_some() {
        click_id(&mut h, "edit.toolbar.recordScreen");
    } else {
        let ctx = h.ctx.clone();
        effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "record.screen", json!({})).unwrap();
        h.run_steps(2);
    }
    assert!(h.state().auto.find("dialog.recordScreen.record").is_some(), "the recorder is open");
    assert!(h.state().auto.find("dialog.recordScreen.hideApp").is_some(), "whole screen: the hide option shows");
    click_id(&mut h, "dialog.recordScreen.countIn");
    click_id(&mut h, "dialog.recordScreen.record");
    let t0 = std::time::Instant::now();
    loop {
        h.run_steps(1);
        std::thread::sleep(std::time::Duration::from_millis(20));
        let t = h.state().auto.find("dialog.recordScreen.time").map(|e| e.label.clone()).unwrap_or_default();
        if t.starts_with("0:01") || t0.elapsed().as_secs() > 15 {
            break;
        }
    }
    assert!(h.state().auto.find("recordControl.stop").is_some(), "the Stop window shows while the screen records");
    click_id(&mut h, "dialog.recordScreen.stop");
    let status = h.state().auto.find("dialog.recordScreen.status").map(|e| e.label.clone()).unwrap_or_default();
    assert!(status.starts_with("Screen recording added"), "{status}");
    let comp = h.state().session.active_comp().unwrap();
    let l = comp.layers.iter().find(|l| l.clip.as_ref().is_some_and(|m| m.video.is_some())).expect("a video clip");
    assert!((l.in_point.seconds() - 1.0).abs() < 1e-6, "at the playhead: {:?}", l.in_point);
    assert!(dir.join("Recordings").join("Screen recording 1.mp4").is_file());
    // Record another, as a webcam: no hide option, no Stop window.
    click_id(&mut h, "dialog.recordScreen.again");
    click_id(&mut h, "dialog.recordScreen.mode.webcam");
    assert!(h.state().auto.find("dialog.recordScreen.hideApp").is_none());
    click_id(&mut h, "dialog.recordScreen.record");
    h.run_steps(5);
    assert!(h.state().auto.find("recordControl.stop").is_none(), "a webcam recording has no Stop window");
    click_id(&mut h, "dialog.recordScreen.discard");
    assert!(h.state().auto.find("dialog.recordScreen.record").is_some(), "back to the choices");
    assert!(!dir.join("Recordings").join("Webcam recording 1.mp4").exists(), "discarded");
    click_id(&mut h, "dialog.recordScreen.close");
    // The frame that closed it still registered its widgets: one more without it.
    h.run_steps(2);
    assert!(h.state().auto.find("dialog.recordScreen.record").is_none(), "closed");
    let _ = std::fs::remove_dir_all(&dir);
}

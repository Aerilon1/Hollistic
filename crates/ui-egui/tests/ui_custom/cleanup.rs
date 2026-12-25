//! Edit ▸ Clean Up ▸ Remove Silence driven through the Edit timeline's toolbar button and
//! the dialog (egui_kittest): the audio is measured, the status shows what would go, Apply cuts.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, Rect, pos2, vec2};
use egui_kittest::Harness;
use egui_kittest::kittest::Queryable;
use serde_json::json;

/// Loud everywhere except [2, 3) and [5, 6) s.
struct Speech;
impl FootageSource for Speech {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some(
            (0..frames)
                .flat_map(|i| {
                    let s = t.seconds() + i as f64 / rate as f64;
                    let quiet = (2.0..3.0).contains(&s) || (5.0..6.0).contains(&s);
                    let v = if quiet { 0.000_45 } else { 0.14 } * (i as f32 * 0.3).sin();
                    [v, v]
                })
                .collect(),
        )
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(10.0),
            has_video: true,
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

#[test]
fn remove_silence_dialog_previews_and_applies() {
    let mut s = Session { footage: Arc::new(Speech), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/cleanup-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    // The footage file doesn't exist: dismiss the missing-footage notice.
    h.state_mut().dialog = None;
    h.run_steps(2);
    let at = rect(&h, "edit.toolbar.removeSilence").center();
    click(&mut h, at);
    // The measuring job runs in the background; the preview follows.
    let mut status = String::new();
    for _ in 0..200 {
        h.state_mut().session.poll_jobs();
        h.step();
        status = h.state().auto.find("cleanup.silence.status").map(|e| e.label.clone()).unwrap_or_default();
        if status.starts_with("Removes") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(status.starts_with("Removes") && status.ends_with("in 2 cuts"), "status `{status}`, app status `{}`", h.state().ui.status);
    let at = rect(&h, "cleanup.silence.ok").center();
    click(&mut h, at);
    let c = h.state().session.active_comp().unwrap();
    let n = c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).count();
    assert_eq!(n, 3);
    h.run_steps(2);
    assert!(
        h.state().auto.find("cleanup.silence.ok").is_none(),
        "the dialog closes after Apply: {:?} / {}",
        h.state().auto.find("cleanup.silence.status").map(|e| e.label.clone()),
        h.state().ui.status
    );
}

/// Speech inside `SPOKEN`'s words and a held "uhh" at [1.45, 1.75) s.
struct Hesitant;
const SPOKEN: &[(&str, f64, f64)] = &[
    ("Welcome", 0.2, 0.6),
    ("to", 0.65, 0.75),
    ("the", 0.8, 0.9),
    ("show.", 0.95, 1.4),
    ("Today", 1.8, 2.1),
    ("the", 2.2, 2.3),
    ("the", 2.4, 2.5),
    ("river,", 2.55, 2.9),
    ("um,", 3.2, 3.5),
    ("runs", 3.8, 4.1),
    ("south.", 4.15, 4.6),
];
impl FootageSource for Hesitant {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, _: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        Some(
            (0..frames)
                .flat_map(|i| {
                    let s = t.seconds() + i as f64 / rate as f64;
                    let loud = (1.45..1.75).contains(&s) || SPOKEN.iter().any(|w| (w.1..w.2).contains(&s));
                    // A 150 Hz voice (held sounds must be voiced).
                    let v = if loud { 0.14 } else { 0.000_45 } * (s * 150.0 * std::f64::consts::TAU).sin() as f32;
                    [v, v]
                })
                .collect(),
        )
    }
}

#[test]
fn remove_filler_words_dialog_lists_hits_and_keeps_unchecked_ones() {
    let mut s = Session { footage: Arc::new(Hesitant), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/fillers-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let words: Vec<serde_json::Value> = SPOKEN.iter().map(|(w, a, b)| json!({"text": w, "start": a, "end": b})).collect();
    s.execute("captions.setTranscript", json!({"item": item, "words": words, "covered": [[0, 10]]})).unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    let ctx = h.ctx.clone();
    effectcraft_ui_egui::menus::invoke(h.state_mut(), &ctx, "edit.removeFillersDialog", json!({})).unwrap();
    let mut status = String::new();
    for _ in 0..200 {
        h.state_mut().session.poll_jobs();
        h.step();
        status = h.state().auto.find("cleanup.fillers.status").map(|e| e.label.clone()).unwrap_or_default();
        if status.starts_with("Removes") && status.ends_with("3 cuts") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(status.ends_with("in 3 cuts"), "status `{status}`, app status `{}`", h.state().ui.status);
    // Keep the stutter (the second hit).
    let at = rect(&h, "cleanup.fillers.hit.1").center();
    click(&mut h, at);
    h.run_steps(2);
    let status = h.state().auto.find("cleanup.fillers.status").map(|e| e.label.clone()).unwrap_or_default();
    assert!(status.ends_with("in 2 cuts"), "{status}");
    let at = rect(&h, "cleanup.fillers.ok").center();
    click(&mut h, at);
    let c = h.state().session.active_comp().unwrap();
    let n = c.layers.iter().filter(|l| l.source.item() == Some(ItemId(item))).count();
    assert_eq!(n, 3, "two cuts leave three pieces (video and audio are one clip here)");
    h.run_steps(2);
    assert!(h.state().auto.find("cleanup.fillers.ok").is_none());
}

/// While "Based on" is the gaps between words, the level histogram and threshold are hidden.
#[test]
fn remove_silence_hides_the_level_controls_for_word_gaps() {
    let mut s = Session { footage: Arc::new(Speech), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 320, "height": 180, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/ui/cleanup-talk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    h.state_mut().dialog = None;
    h.run_steps(2);
    let at = rect(&h, "edit.toolbar.removeSilence").center();
    click(&mut h, at);
    h.run_steps(3);
    assert!(h.state().auto.find("cleanup.silence.levels").is_some() && h.state().auto.find("cleanup.silence.threshold").is_some());
    let at = rect(&h, "cleanup.silence.basedOn").center();
    click(&mut h, at);
    h.get_by_label("Gaps between words (transcribed clips)").click();
    h.run_steps(4);
    assert!(h.state().auto.find("cleanup.silence.basedOn").is_some());
    assert!(h.state().auto.find("cleanup.silence.levels").is_none(), "no histogram");
    assert!(h.state().auto.find("cleanup.silence.threshold").is_none(), "no threshold");
    assert!(h.state().auto.find("cleanup.silence.minSilence").is_some(), "the gap length still applies");
}

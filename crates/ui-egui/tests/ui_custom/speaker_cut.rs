//! Composition ▸ Sequence ▸ Cut to Active Speaker… driven through its dialog
//! (egui_kittest): it pairs V1 / V2 with A1 / A2, measures the sound, counts the cuts, and Apply
//! runs `edit.cutToSpeaker` in one undo step.

use std::sync::Arc;

use effectcraft_engine::Session;
use effectcraft_engine::project::{Footage, FootageKind, ItemId};
use effectcraft_engine::render::{FootageSource, Image};
use effectcraft_engine::time::{FrameRate, Tick};
use effectcraft_ui_egui::EffectcraftApp;
use egui::{Event, Modifiers, Pos2, pos2, vec2};
use egui_kittest::Harness;
use serde_json::json;

const A_TURNS: [(f64, f64); 2] = [(0.0, 3.0), (6.0, 9.0)];
const B_TURNS: [(f64, f64); 1] = [(3.0, 6.0)];

/// `mic-a.wav` hears A loud and B 20 dB down, `mic-b.wav` the other way round.
struct Voices;
impl FootageSource for Voices {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, item: ItemId, f: &Footage, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        self.audio_track(item, f, 0, t, frames, rate)
    }
    fn audio_track(&self, _: ItemId, f: &Footage, _: u32, t: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let (own, other): (&[(f64, f64)], &[(f64, f64)]) = if f.path.contains("mic-b") { (&B_TURNS, &A_TURNS) } else { (&A_TURNS, &B_TURNS) };
        let on = |turns: &[(f64, f64)], s: f64| turns.iter().any(|(a, b)| (*a..*b).contains(&s));
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = t.seconds() + i as f64 / rate as f64;
            let tone = (std::f64::consts::TAU * 150.0 * s).sin();
            let v = if on(own, s) {
                0.14
            } else if on(other, s) {
                0.014
            } else {
                0.0005
            } * tone;
            out.push(v as f32);
            out.push(v as f32);
        }
        // A slow file, so a test can stop its measure part way.
        if f.path.contains("slow") {
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        Some(out)
    }
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let wav = path.ends_with(".wav");
        Ok(Footage {
            path: path.to_string(),
            kind: if wav { FootageKind::Audio } else { FootageKind::Video },
            width: 64,
            height: 36,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(9.0),
            has_video: !wav,
            has_audio: wav,
            loop_count: 1,
            ..Default::default()
        })
    }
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

/// A podcast sequence (cameras on V1 / V2, mics on A1 / A2; `tag` names the files apart: the
/// envelopes are cached per file) with the dialog open.
fn open_dialog(tag: &str) -> (Harness<'static, EffectcraftApp>, Vec<u64>) {
    let mut s = Session { footage: Arc::new(Voices), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Podcast", "width": 64, "height": 36, "frameRate": 30, "duration": 9})).unwrap();
    let mut items = vec![];
    for (path, lane) in [
        (format!("/ui/{tag}-cam-a.mp4"), json!({"lane": 0})),
        (format!("/ui/{tag}-cam-b.mp4"), json!({"lane": 1})),
        (format!("/ui/{tag}-mic-a.wav"), json!({"audioLane": 0})),
        (format!("/ui/{tag}-mic-b.wav"), json!({"audioLane": 1})),
    ] {
        let item = s.execute("file.import", json!({"paths": [path]})).unwrap()["items"][0].as_u64().unwrap();
        let mut p = lane;
        p["item"] = json!(item);
        p["time"] = json!(0.0);
        p["mode"] = json!("overwrite");
        s.execute("clip.add", p).unwrap();
        items.push(item);
    }
    let mut h = Harness::builder().with_size(vec2(1600.0, 1000.0)).build_eframe(|_| EffectcraftApp::new(s));
    h.run_steps(4);
    // The footage files don't exist: dismiss the missing-footage notice.
    h.state_mut().dialog = None;
    h.run_steps(2);
    // Composition ▸ Sequence ▸ Cut to Active Speaker… (the menu row's command).
    h.state_mut().session.execute("edit.cutToSpeakerDialog", json!({})).unwrap();
    h.run_steps(2);
    assert!(h.state().auto.find("speakercut.status").is_some(), "the dialog is open: {}", h.state().ui.status);
    assert!(label(&h, "speakercut.row.0.picture").starts_with("V1 · "), "{}", label(&h, "speakercut.row.0.picture"));
    assert!(label(&h, "speakercut.row.1.picture").starts_with("V2 · "));
    assert_eq!(label(&h, "speakercut.row.0.voice"), "A1");
    assert_eq!(label(&h, "speakercut.row.1.voice"), "A2");
    (h, items)
}

#[test]
fn the_dialog_pairs_the_tracks_counts_the_cuts_and_applies() {
    let _turn = crate::common::turn();
    let (mut h, items) = open_dialog("sc");
    // The sound is measured in the background; the count follows.
    let mut status = String::new();
    for _ in 0..400 {
        h.state_mut().session.poll_jobs();
        h.step();
        status = label(&h, "speakercut.status");
        if status.ends_with("cuts") || status.ends_with("cut") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(status, "2 cuts", "app status `{}`", h.state().ui.status);
    // A picture of the dialog for a look at the layout: `SPEAKERCUT_SNAPSHOT=<png>`.
    if let Some(out) = std::env::var_os("SPEAKERCUT_SNAPSHOT") {
        let img = h.render().expect("render");
        img.save(std::path::PathBuf::from(out)).unwrap();
    }
    let steps = h.state().session.history.undo.len();
    let e = h.state().auto.find("speakercut.ok").expect("Apply").clone();
    click(&mut h, pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0));
    let c = h.state().session.active_comp().unwrap();
    let mut v1: Vec<(f64, u64)> = c
        .layers
        .iter()
        .filter(|l| l.clip.as_ref().and_then(|m| m.video) == Some(0))
        .map(|l| (l.in_point.seconds(), l.source.item().map_or(0, |i| i.0)))
        .collect();
    v1.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(v1.iter().map(|x| x.1).collect::<Vec<_>>(), vec![items[0], items[1], items[0]], "{v1:?} / {}", h.state().ui.status);
    assert!((v1[1].0 - 3.0).abs() <= 1.0 / 30.0 + 1e-9 && (v1[2].0 - 6.0).abs() <= 1.0 / 30.0 + 1e-9, "{v1:?}");
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
    h.run_steps(2);
    assert!(h.state().auto.find("speakercut.ok").is_none(), "the dialog closes after Apply");
}

/// A measure stopped part way (Cancel in the Jobs list) left the dialog on
/// "Measuring the audio…" for ever with Apply off. Now it says the audio isn't measured, and Apply
/// measures the rest, then cuts, in one undo step.
#[test]
fn a_stopped_measure_leaves_apply_to_measure_then_cut() {
    let _turn = crate::common::turn();
    let (mut h, items) = open_dialog("sc-slow");
    let job = h.state().session.jobs().into_iter().find(|j| j.kind == "silence" && j.running).expect("the dialog measures the sound").id;
    assert_eq!(h.state_mut().session.execute("jobs.cancel", json!({"job": job})).unwrap()["cancelled"], json!(true));
    let mut status = String::new();
    for _ in 0..400 {
        h.state_mut().session.poll_jobs();
        h.step();
        status = label(&h, "speakercut.status");
        if !h.state().session.jobs().iter().any(|j| j.kind == "silence" && j.running) && status.contains("isn't measured") {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(status.contains("isn't measured"), "`{status}`");
    let steps = h.state().session.history.undo.len();
    let e = h.state().auto.find("speakercut.ok").expect("Apply").clone();
    click(&mut h, pos2(e.rect[0] + e.rect[2] / 2.0, e.rect[1] + e.rect[3] / 2.0));
    h.run_steps(2);
    assert!(h.state().auto.find("speakercut.ok").is_none(), "Apply ran (the dialog closed): {}", h.state().ui.status);
    for _ in 0..800 {
        h.state_mut().session.poll_jobs();
        h.step();
        if h.state().session.history.undo.len() > steps {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let c = h.state().session.active_comp().unwrap();
    let mut v1: Vec<(f64, u64)> = c
        .layers
        .iter()
        .filter(|l| l.clip.as_ref().and_then(|m| m.video) == Some(0))
        .map(|l| (l.in_point.seconds(), l.source.item().map_or(0, |i| i.0)))
        .collect();
    v1.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!(v1.iter().map(|x| x.1).collect::<Vec<_>>(), vec![items[0], items[1], items[0]], "{v1:?} / {}", h.state().ui.status);
    assert_eq!(h.state().session.history.undo.len(), steps + 1, "one undo step");
}

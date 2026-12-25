//! Preserve Pitch through the commands: `layer.timeStretch {preservePitch}`,
//! `layer.setPreservePitch` and upstream's `layer.stretchOutToTime` on a Preserve-Pitch layer.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;
use std::sync::Arc;

use effectcraft_project::audio_pitch::preserve_pitch;
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const SR: u32 = 48_000;

/// A 1 kHz sine by source sample.
struct Tone;

impl FootageSource for Tone {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        let len = f.duration.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let v = if (0..len).contains(&j) { (0.5 * (TAU * 1000.0 * j as f64 / f64::from(rate)).sin()) as f32 } else { 0.0 };
                    [v, v]
                })
                .collect(),
        )
    }
}

/// A 10 s comp with a 2 s layer of footage (`audio`: with sound) at 0.
fn scene(path: &str, audio: bool) -> (Session, LayerId) {
    let mut s = Session { footage: Arc::new(Tone), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 25, "duration": 10.0})).unwrap();
    let f = Footage {
        path: path.into(),
        kind: if audio { FootageKind::Audio } else { FootageKind::Video },
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(2.0),
        has_audio: audio,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Clip", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    s.state.selected_layers = vec![lid];
    (s, lid)
}

fn layer(s: &Session, lid: LayerId) -> Layer {
    s.active_comp().unwrap().layer(lid).unwrap().clone()
}

/// The frequency of the left channel over comp seconds `a .. b` (upward zero crossings).
fn freq(s: &Session, a: f64, b: f64) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let n = ((b - a) * f64::from(SR)) as usize;
    let y = effectcraft_render::audio::mix_comp(&s.project, s.footage.as_ref(), None, cid, Tick::from_seconds_f64(a), n, SR);
    let v: Vec<f32> = y.iter().step_by(2).copied().collect();
    let ups: Vec<usize> = (1..v.len()).filter(|i| v[i - 1] < 0.0 && v[*i] >= 0.0).collect();
    (ups.len() - 1) as f64 / ((ups[ups.len() - 1] - ups[0]) as f64 / f64::from(SR))
}

#[test]
fn time_stretch_sets_preserve_pitch_in_the_same_undo_step() {
    let (mut s, lid) = scene("engine-pitch-stretch.wav", true);
    let undo = s.history.undo.len();
    s.execute("layer.timeStretch", json!({"layers": [lid.0], "percent": 200.0, "preservePitch": true})).unwrap();
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let l = layer(&s, lid);
    assert_eq!(l.stretch, 200.0);
    assert!(preserve_pitch(&l));
    let f = freq(&s, 0.5, 3.5);
    assert!((f / 1000.0 - 1.0).abs() < 0.01, "plays at pitch: {f} Hz");
    s.execute("edit.undo", json!({})).unwrap();
    let l = layer(&s, lid);
    assert_eq!(l.stretch, 100.0);
    assert!(!preserve_pitch(&l), "undo clears both");
}

#[test]
fn set_preserve_pitch_is_one_step_and_off_removes_it() {
    let (mut s, lid) = scene("engine-pitch-set.wav", true);
    let orig = serde_json::to_string(&layer(&s, lid)).unwrap();
    let undo = s.history.undo.len();
    let r = s.execute("layer.setPreservePitch", json!({"on": true})).unwrap();
    assert_eq!(r["layers"], json!([lid.0]));
    assert!(preserve_pitch(&layer(&s, lid)));
    assert_eq!(s.history.undo.len(), undo + 1);
    s.execute("layer.setPreservePitch", json!({"on": false})).unwrap();
    assert_eq!(serde_json::to_string(&layer(&s, lid)).unwrap(), orig, "off: the layer as it was");
    assert!(s.execute("layer.setPreservePitch", json!({})).is_err(), "`on` is required");
}

#[test]
fn a_layer_without_sound_is_refused() {
    let (mut s, lid) = scene("engine-pitch-silent.mp4", false);
    let e = s.execute("layer.setPreservePitch", json!({"layers": [lid.0], "on": true})).unwrap_err().to_string();
    assert!(e.contains("needs a layer with sound"), "{e}");
    // Time Stretch still stretches it and leaves the setting off.
    s.execute("layer.timeStretch", json!({"layers": [lid.0], "percent": 150.0, "preservePitch": true})).unwrap();
    let l = layer(&s, lid);
    assert_eq!(l.stretch, 150.0);
    assert!(!preserve_pitch(&l));
}

#[test]
fn stretching_the_out_point_keeps_the_setting_and_the_pitch() {
    let (mut s, lid) = scene("engine-pitch-out.wav", true);
    s.execute("layer.setPreservePitch", json!({"on": true})).unwrap();
    s.execute("time.set", json!({"time": 3.0})).unwrap();
    s.execute("layer.stretchOutToTime", json!({})).unwrap();
    let l = layer(&s, lid);
    assert!((l.stretch - 150.0).abs() < 1.0, "{}", l.stretch);
    assert!(preserve_pitch(&l), "the wrapper keeps the layer's own setting");
    let f = freq(&s, 0.3, 2.7);
    assert!((f / 1000.0 - 1.0).abs() < 0.01, "plays at pitch: {f} Hz");
}

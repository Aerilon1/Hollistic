//! The restoration helpers `audio.noiseProfile` and `audio.detectHum`
//! (`engine/src/commands/audio_restore.rs`) on a layer of synthetic footage.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;
use std::sync::Arc;

use effectcraft_effects::audio_restore::{HUM_ID, NOISE_ID, PROFILE, Profile};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, Value};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// 2 s of quiet room tone, then a loud "voice"; or (`hum`) a 60 Hz hum with harmonics.
struct Voice {
    hum: bool,
}

fn white(j: i64) -> f64 {
    let mut x = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

impl FootageSource for Voice {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, _: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        Some(
            (0..frames as i64)
                .flat_map(|i| {
                    let j = j0 + i;
                    let t = j as f64 / f64::from(rate);
                    let v = if self.hum {
                        (1..=4).map(|k| 0.1 / k as f64 * (TAU * 60.0 * k as f64 * t).sin()).sum::<f64>() + 0.01 * white(j)
                    } else {
                        0.002 * white(j) + if t >= 2.0 { 0.3 * (TAU * 220.0 * t).sin() * (0.6 + 0.4 * (TAU * 3.0 * t).sin()) } else { 0.0 }
                    };
                    [v as f32, v as f32]
                })
                .collect(),
        )
    }
}

/// A 5 s comp with one 5 s audio layer of [`Voice`] carrying effect `id`; its uid.
fn scene(hum: bool, id: &str) -> (Session, LayerId, u64) {
    let mut s = Session { footage: Arc::new(Voice { hum }), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 25, "duration": 5.0})).unwrap();
    let f = Footage {
        path: format!("engine-restore-{hum}.wav"),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(25, 1),
        duration: Tick::from_seconds_f64(5.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Voice", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    let r = s.execute("effect.apply", json!({"layers": [lid.0], "effect": id})).unwrap();
    let uid = r["effects"][0].as_u64().unwrap();
    (s, lid, uid)
}

fn value(s: &Session, lid: LayerId, uid: u64, prop: &str) -> Value {
    let cid = s.active_comp_id().unwrap();
    let l = s.project.comp(cid).unwrap().layer(lid).unwrap();
    l.props.group("effects").unwrap().groups().find(|g| g.uid == uid).unwrap().get(prop).unwrap().value.clone()
}

#[test]
fn the_noise_profile_comes_from_the_room_tone_and_undoes() {
    let (mut s, lid, uid) = scene(false, NOISE_ID);
    assert_eq!(value(&s, lid, uid, PROFILE), Value::Str(String::new()));
    let undo = s.history.undo.len();
    let r = s.execute("audio.noiseProfile", json!({"layer": lid.0})).unwrap();
    let (a, b) = (r["start"].as_f64().unwrap(), r["end"].as_f64().unwrap());
    assert!(a >= 0.0 && b <= 2.0 && (b - a - 0.5).abs() < 1e-3, "the quiet span {a}-{b} lies in the room tone");
    assert_eq!(s.history.undo.len(), undo + 1, "one undo step");
    let Value::Str(json) = value(&s, lid, uid, PROFILE) else { panic!("a string") };
    let prof = Profile::parse(&json).expect("a profile");
    // The room tone (−59 dB per bin) and nothing of the voice (above −30 dB at 220 Hz).
    assert!(prof.db.iter().all(|v| *v < -50.0), "{:?}", &prof.db[..8]);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(value(&s, lid, uid, PROFILE), Value::Str(String::new()), "undo removes the profile");
}

#[test]
fn a_given_span_is_used_and_one_outside_the_layer_is_refused() {
    let (mut s, lid, uid) = scene(false, NOISE_ID);
    let r = s.execute("audio.noiseProfile", json!({"layer": lid.0, "effect": uid, "start": 3.0, "end": 4.0})).unwrap();
    assert_eq!((r["start"].as_f64(), r["end"].as_f64()), (Some(3.0), Some(4.0)));
    let Value::Str(json) = value(&s, lid, uid, PROFILE) else { panic!("a string") };
    // Over the voice the 220 Hz bin is loud.
    let prof = Profile::parse(&json).unwrap();
    let bin = (220.0 * prof.size as f64 / f64::from(prof.rate)).round() as usize;
    assert!(prof.db[bin] > -30.0, "{}", prof.db[bin]);
    let e = s.execute("audio.noiseProfile", json!({"layer": lid.0, "start": 6.0, "end": 7.0})).unwrap_err().to_string();
    assert!(e.contains("outside layer Voice"), "{e}");
    // A layer without the effect.
    let (mut h, hl, _) = scene(true, HUM_ID);
    let e = h.execute("audio.noiseProfile", json!({"layer": hl.0})).unwrap_err().to_string();
    assert!(e.contains("no Noise Reduction"), "{e}");
}

#[test]
fn detect_hum_picks_60_hz() {
    let (mut s, lid, uid) = scene(true, HUM_ID);
    assert_eq!(value(&s, lid, uid, "fundamental"), Value::Enum(0));
    let undo = s.history.undo.len();
    let r = s.execute("audio.detectHum", json!({"layer": lid.0})).unwrap();
    assert_eq!(r["fundamental"], json!(60.0));
    assert_eq!(value(&s, lid, uid, "fundamental"), Value::Enum(1));
    // Detect says what it found.
    assert!(s.events.iter().any(|e| matches!(e, effectcraft_engine::Event::Toast { message, error: false } if message == "Detected 60 Hz hum")));
    assert_eq!(s.history.undo.len(), undo + 1);
}

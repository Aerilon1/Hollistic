//! `audio.detectBeats` (`engine/src/cmd/beats.rs`): beat and downbeat markers on a
//! clip of synthetic music, a re-run that doesn't duplicate them, one undo step, the options, the
//! refusals and the Layer ▸ Audio row.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::TAU;
use std::sync::Arc;

use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, Marker};
use effectcraft_render::{FootageSource, Image};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// 120 bpm music from source 0: a kick on every beat, a snare on 2 and 4, a chord per bar.
struct Music;

const BEAT: f64 = 0.5;

fn noise(j: i64) -> f64 {
    let mut x = (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    x ^= x >> 31;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 29;
    (x >> 11) as f64 / (1u64 << 52) as f64 - 1.0
}

fn music(j: i64, rate: f64) -> f64 {
    const CHORDS: [[f64; 3]; 4] = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [261.63, 329.63, 392.0], [196.0, 246.94, 293.66]];
    let t = j as f64 / rate;
    if t < 0.0 {
        return 0.0;
    }
    let k = (t / BEAT).floor();
    let dt = t - k * BEAT;
    let mut v = 0.5 * (TAU * (50.0 * dt + 3.0 * (1.0 - (-dt / 0.03).exp()))).sin() * (-dt / 0.08).exp();
    if k as i64 % 2 == 1 {
        v += 0.18 * noise(j) * (-dt / 0.06).exp();
    }
    let bar = (t / (4.0 * BEAT)).floor();
    let in_bar = t - bar * 4.0 * BEAT;
    let env = (in_bar / 0.03).min(1.0) * ((4.0 * BEAT - in_bar) / 0.03).min(1.0);
    let tone: f64 = CHORDS[bar as usize % 4].iter().map(|f| (1..=3).map(|h| (TAU * f * f64::from(h) * t).sin() / f64::from(h)).sum::<f64>()).sum();
    v + env * 0.1 * tone / 5.5
}

impl FootageSource for Music {
    fn frame(&self, _: ItemId, _: &Footage, _: Tick) -> Option<Arc<Image>> {
        None
    }
    fn audio(&self, _: ItemId, f: &Footage, start: Tick, frames: usize, rate: u32) -> Option<Vec<f32>> {
        let j0 = start.to_units_floor(i64::from(rate));
        let end = f.duration.to_units_floor(i64::from(rate));
        Some((0..frames as i64).map(|i| j0 + i).map(|j| if j < end { music(j, f64::from(rate)) as f32 } else { 0.0 }).flat_map(|v| [v, v]).collect())
    }
}

/// A 30 fps, 20 s comp with a 16 s clip of [`Music`] (file `name`: the feature cache is keyed by
/// it) placed at comp 1 s, selected; and a solid.
fn scene(name: &str) -> (Session, LayerId, LayerId) {
    let mut s = Session { footage: Arc::new(Music), ..Default::default() };
    s.execute("comp.new", json!({"name": "Main", "width": 32, "height": 18, "frameRate": 30, "duration": 20.0})).unwrap();
    let f = Footage {
        path: format!("engine-beats-{name}.wav"),
        kind: FootageKind::Audio,
        frame_rate: FrameRate::new(30, 1),
        duration: Tick::from_seconds_f64(16.0),
        has_audio: true,
        loop_count: 1,
        ..Default::default()
    };
    let item = Arc::make_mut(&mut s.project).add_item("Song", effectcraft_color::Label::SeaFoam, None, ItemKind::Footage(f));
    let solid = LayerId(s.execute("layer.newSolid", json!({"name": "Solid", "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap());
    let lid = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 1.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layers": [lid.0]})).unwrap();
    (s, lid, solid)
}

fn markers(s: &Session) -> Vec<Marker> {
    s.active_comp().unwrap().markers.clone()
}

fn times(ms: &[Marker]) -> Vec<f64> {
    ms.iter().map(|m| (m.time.seconds() * 1000.0).round() / 1000.0).collect()
}

/// 2350 items 2 and 3: the markers, the reply's bpm, a re-run, Undo, and the menu row.
#[test]
fn detect_beats_marks_the_beats_and_downbeats_in_one_undo_step() {
    let (mut s, lid, _) = scene("main");
    s.execute("markers.set", json!({"new": true, "time": 0.5, "comment": "Intro"})).unwrap();
    let r = s.execute("audio.detectBeats", json!({"wait": true})).unwrap();
    assert!((r["bpm"].as_f64().unwrap() - 120.0).abs() < 0.6, "{r}");
    assert_eq!(r["clips"][0]["layer"], json!(lid.0));
    assert_eq!(r["clips"][0]["steady"], json!(true), "{r}");
    let ms = markers(&s);
    let beats: Vec<&Marker> = ms.iter().filter(|m| m.comment != "Intro").collect();
    // 32 beats at comp 1 + 0.5 k (each exactly a frame at 30 fps), 8 of them downbeats.
    let want: Vec<f64> = (0..32).map(|k| 1.0 + 0.5 * f64::from(k)).collect();
    assert_eq!(times(&beats.iter().map(|m| (*m).clone()).collect::<Vec<_>>()), want);
    assert_eq!(r["added"], json!(32), "{r}");
    let downs: Vec<&&Marker> = beats.iter().filter(|m| m.comment.starts_with("Bar ")).collect();
    assert_eq!(downs.len(), 8);
    assert_eq!(downs[0].comment, "Bar 1");
    assert_eq!(downs[0].time, Tick::from_seconds_f64(1.0), "the downbeat is the first beat");
    assert_ne!(downs[0].label, beats[1].label, "downbeats and beats in two colours");
    assert_eq!(beats[1].comment, "Beat 1.2");
    // A re-run replaces its own markers: no duplicates, the user's marker stays.
    let r2 = s.execute("audio.detectBeats", json!({"layer": lid.0, "wait": true})).unwrap();
    assert_eq!((r2["added"].as_u64(), r2["removed"].as_u64()), (Some(32), Some(32)), "{r2}");
    assert_eq!(markers(&s), ms);
    // Another run replaces them in one undo step (the identical re-run changed nothing: no step).
    let r3 = s.execute("audio.detectBeats", json!({"every": 2, "wait": true})).unwrap();
    assert_eq!((r3["added"].as_u64(), r3["removed"].as_u64()), (Some(16), Some(32)), "{r3}");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(markers(&s), ms, "one Undo brings the first run's markers back");
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(times(&markers(&s)), vec![0.5], "only the user's marker");
    // The Clip ▸ Audio row runs the command.
    let row = effectcraft_engine::menus::entries().into_iter().find(|(_, e)| e.command == "audio.detectBeats").expect("menu row");
    assert_eq!((row.0, row.1.label.as_str()), (vec!["Clip".to_string(), "Audio".to_string()], "Detect Beats"));
    assert!(s.is_enabled("audio.detectBeats"));
    let mut p = if row.1.params.is_null() { json!({}) } else { row.1.params.clone() };
    p["wait"] = json!(true);
    s.execute(&row.1.command, p).unwrap();
    assert_eq!(markers(&s).len(), 33);
}

/// `every`, `kind` and `replace: false`.
#[test]
fn every_and_kind_pick_the_beats() {
    let (mut s, lid, _) = scene("options");
    let r = s.execute("audio.detectBeats", json!({"every": 2, "wait": true})).unwrap();
    assert_eq!(r["added"], json!(16), "{r}");
    assert_eq!(times(&markers(&s))[..3], [1.0, 2.0, 3.0], "beats 1 and 3");
    s.execute("audio.detectBeats", json!({"kind": "downbeats", "wait": true})).unwrap();
    assert_eq!(times(&markers(&s)), (0..8).map(|b| 1.0 + 2.0 * f64::from(b)).collect::<Vec<_>>());
    assert!(markers(&s).iter().all(|m| m.comment.starts_with("Bar ")));
    s.execute("audio.detectBeats", json!({"every": "bar", "kind": "beats", "wait": true})).unwrap();
    assert!(markers(&s).iter().all(|m| m.comment.ends_with(".1")), "beats only: the bar's first beat as a beat");
    // Without replace, beats already marked aren't doubled; the new ones are added.
    let r = s.execute("audio.detectBeats", json!({"layer": lid.0, "replace": false, "wait": true})).unwrap();
    assert_eq!((r["added"].as_u64(), r["removed"].as_u64()), (Some(24), Some(0)), "{r}");
    assert_eq!(markers(&s).len(), 32);
}

/// No selection, a solid, bad options: an error saying what to do, and nothing changes.
#[test]
fn detect_beats_refuses_what_it_cannot_read() {
    let (mut s, _, solid) = scene("refuse");
    s.execute("layer.select", json!({"layers": [solid.0]})).unwrap();
    assert!(!s.is_enabled("audio.detectBeats"));
    let e = s.execute("audio.detectBeats", json!({"wait": true})).unwrap_err().to_string();
    assert!(e.contains("clip with sound"), "{e}");
    s.execute("layer.select", json!({"layers": []})).unwrap();
    assert!(!s.is_enabled("audio.detectBeats"));
    assert!(s.execute("audio.detectBeats", json!({"wait": true})).is_err());
    for (k, v) in [("every", json!(3)), ("kind", json!("bars")), ("beatsPerBar", json!(0)), ("minBpm", json!(5)), ("maxBpm", json!(70))] {
        let mut p = json!({"layer": "Song", "wait": true});
        p[k] = v;
        let e = s.execute("audio.detectBeats", p).unwrap_err().to_string();
        assert!(e.contains(k), "{k}: {e}");
    }
    assert!(markers(&s).is_empty());
}

/// Background (no `wait`): a job, then the markers once it has finished.
#[test]
fn detect_beats_runs_in_the_background() {
    let (mut s, _, _) = scene("background");
    let r = s.execute("audio.detectBeats", json!({})).unwrap();
    assert_eq!(r["started"], Value::Bool(true), "{r}");
    for _ in 0..2000 {
        s.poll_jobs();
        if !markers(&s).is_empty() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(markers(&s).len(), 32);
}

/// The user's own "Bar 3" / "Beat 1.2" markers inside the clip (the dialog's default
/// label) survive a run and a re-run; and two overlapping clips in one run (a crossfade) both
/// keep their markers (the second clip's replace deleted the first's in the overlap).
#[test]
fn detect_beats_keeps_the_users_markers_and_overlapping_clips() {
    let (mut s, _, _) = scene("review");
    s.execute("markers.set", json!({"new": true, "time": 3.0, "comment": "Bar 3"})).unwrap();
    s.execute("markers.set", json!({"new": true, "time": 4.25, "comment": "Beat 1.2"})).unwrap();
    for _ in 0..2 {
        s.execute("audio.detectBeats", json!({"every": "bar", "wait": true})).unwrap();
        let ms = markers(&s);
        assert!(ms.iter().any(|m| m.comment == "Bar 3" && m.label == effectcraft_color::Label::Red), "{ms:?}");
        assert!(ms.iter().any(|m| m.comment == "Beat 1.2"), "{ms:?}");
        assert_eq!(ms.len(), 2 + 8);
    }
    let (mut s, lid, _) = scene("overlap");
    let src = s.active_comp().unwrap().layer(lid).map(|l| l.source.clone()).unwrap();
    let effectcraft_project::LayerSource::Footage { item } = src else { panic!("footage") };
    let other = LayerId(s.execute("layer.addItem", json!({"item": item.0, "time": 1.25})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.select", json!({"layers": [lid.0, other.0]})).unwrap();
    let r = s.execute("audio.detectBeats", json!({"wait": true})).unwrap();
    assert_eq!(r["clips"].as_array().map(Vec::len), Some(2), "{r}");
    assert_eq!(markers(&s).len(), 64, "both clips' 32 beats: {r}");
    let r = s.execute("audio.detectBeats", json!({"wait": true})).unwrap();
    assert_eq!((r["added"].as_u64(), r["removed"].as_u64()), (Some(64), Some(64)), "{r}");
}

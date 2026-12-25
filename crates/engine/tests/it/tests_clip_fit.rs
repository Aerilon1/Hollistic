//! Settings ▸ Editing ▸ Scale Clips to Sequence: a clip whose picture size differs
//! from its sequence's is scaled to Fit (the default), Fill or not at all when `clip.add` adds it
//! (16:9 footage on a 9:16 sequence stayed at 100 %, a band across the middle); the Layer view
//! (`layer.addItem`) keeps 100 %.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

/// `*_wide.mp4`: 1920×1080; `*_tall.mp4`: 1080×1920; `*.wav`: sound only. 5 s at 30 fps.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        let (w, h, video) = if path.ends_with("_wide.mp4") {
            (1920, 1080, true)
        } else if path.ends_with("_tall.mp4") {
            (1080, 1920, true)
        } else {
            (0, 0, false)
        };
        Ok(Footage {
            path: path.to_string(),
            kind: if video { FootageKind::Video } else { FootageKind::Audio },
            width: w,
            height: h,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(5.0),
            has_video: video,
            has_audio: true,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// A 1080×1920 (9:16) sequence and its footage items (wide, tall, sound).
fn vertical() -> (Session, [u64; 3]) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Vertical", "width": 1080, "height": 1920, "frameRate": 30, "duration": 30})).unwrap();
    let mut ids = [0u64; 3];
    for (i, p) in ["/m/a_wide.mp4", "/m/b_tall.mp4", "/m/c.wav"].iter().enumerate() {
        ids[i] = s.execute("file.import", json!({"paths": [p]})).unwrap()["items"][0].as_u64().unwrap();
    }
    (s, ids)
}

fn add(s: &mut Session, item: u64, time: f64) -> LayerId {
    LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": time})).unwrap()["layer"].as_u64().unwrap())
}

fn scale(s: &Session, id: LayerId) -> [f64; 2] {
    let l = s.active_comp().unwrap().layer(id).unwrap().clone();
    match l.props.prop("transform/scale").unwrap().value {
        KV::Vec3(v) => [v[0], v[1]],
        KV::Vec2(v) => v,
        _ => [f64::NAN; 2],
    }
}

fn near(a: [f64; 2], b: f64) -> bool {
    (a[0] - b).abs() < 1e-6 && (a[1] - b).abs() < 1e-6
}

#[test]
fn wide_footage_on_a_vertical_sequence_fits_by_default() {
    let (mut s, [wide, tall, wav]) = vertical();
    assert_eq!(s.prefs.get("editing.scaleClips"), Some(json!("fit")), "Fit is the default");
    let a = add(&mut s, wide, 0.0);
    assert!(near(scale(&s, a), 56.25), "{:?}", scale(&s, a));
    // Same size as the sequence: 100 % whatever the setting.
    let b = add(&mut s, tall, 5.0);
    assert!(near(scale(&s, b), 100.0));
    // Sound only: no picture to scale.
    add(&mut s, wav, 10.0);
}

#[test]
fn fill_and_none_follow_the_setting() {
    let (mut s, [wide, tall, _]) = vertical();
    s.execute("prefs.set", json!({"key": "editing.scaleClips", "value": "fill"})).unwrap();
    let a = add(&mut s, wide, 0.0);
    assert!((scale(&s, a)[0] - 1920.0 / 1080.0 * 100.0).abs() < 1e-6, "{:?}", scale(&s, a));
    let b = add(&mut s, tall, 5.0);
    assert!(near(scale(&s, b), 100.0), "same size: 100 %");
    s.execute("prefs.set", json!({"key": "editing.scaleClips", "value": "none"})).unwrap();
    let c = add(&mut s, wide, 10.0);
    assert!(near(scale(&s, c), 100.0));
    assert!(s.execute("prefs.set", json!({"key": "editing.scaleClips", "value": "stretch"})).is_err());
}

#[test]
fn the_layer_view_keeps_100_percent() {
    let (mut s, [wide, _, _]) = vertical();
    let l = LayerId(s.execute("layer.addItem", json!({"item": wide, "time": 0.0})).unwrap()["layer"].as_u64().unwrap());
    assert!(near(scale(&s, l), 100.0));
}

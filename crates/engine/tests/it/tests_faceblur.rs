//! Layer ▸ Blur Faces — a bright square stands in for a face (a stand-in face model finds
//! it); the clip gets Face Blur, its faces are tracked through the clip, also when the clip is
//! sped up and trimmed, and the effect hides the square at every time.

use std::sync::Arc;

use effectcraft_effects::faceblur as fx;
use effectcraft_effects::{Buf, EffectCtx, EffectEnv};
use effectcraft_project::{Footage, FootageKind, GroupKind, ItemId, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_segment::face::{Face, FaceModel, Topology};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const W: u32 = 320;
const H: u32 = 180;

/// Where the "face" is across the frame at media time `t`: walks from 0.2 to 0.8 over 4 s.
fn face_x(t: f64) -> f64 {
    0.2 + (t.clamp(0.0, 4.0) / 4.0) * 0.6
}

/// Dark frames with a bright 30 px square at `face_x`.
struct Walk;
impl FootageSource for Walk {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        Some(Arc::new(frame_at(t.seconds())))
    }
}

fn frame_at(t: f64) -> Image {
    let cx = (face_x(t) * W as f64) as i64;
    let cy = (0.4 * H as f64) as i64;
    let mut img = Image::new(W, H);
    for y in 0..H as i64 {
        for x in 0..W as i64 {
            let on = (x - cx).abs() < 15 && (y - cy).abs() < 15;
            let v = if on { 0.95 } else { 0.1 };
            img.data[(y * W as i64 + x) as usize] = [v, v, v, 1.0];
        }
    }
    img
}

struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: W,
            height: H,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::from_seconds_f64(5.0),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// Finds the bright square.
struct Bright;
static TOPO: Topology = Topology { outline: &[], landmarks: &[] };
static INFO: effectcraft_segment::ModelInfo = effectcraft_segment::ModelInfo { id: "bright", name: "Bright", ..effectcraft_segment::FACE_LANDMARKER };
impl FaceModel for Bright {
    fn info(&self) -> &'static effectcraft_segment::ModelInfo {
        &INFO
    }
    fn topology(&self) -> &'static Topology {
        &TOPO
    }
    fn find(&self, _: &[[f32; 3]], _: usize, _: usize, _: [f32; 4]) -> effectcraft_segment::Result<Option<Face>> {
        Ok(None)
    }
    fn follow(&self, _: &[[f32; 3]], _: usize, _: usize, _: &Face) -> effectcraft_segment::Result<Option<Face>> {
        Ok(None)
    }
    fn detect_all(&self, rgb: &[[f32; 3]], w: usize, _: usize) -> effectcraft_segment::Result<Vec<([f32; 4], f32)>> {
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for (i, p) in rgb.iter().enumerate() {
            if p[0] > 0.5 {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                b = [b[0].min(x), b[1].min(y), b[2].max(x + 1.0), b[3].max(y + 1.0)];
            }
        }
        Ok(if b[2] > b[0] { vec![(b, 0.95)] } else { vec![] })
    }
}

fn session(face: bool) -> (Session, LayerId) {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Faces", "width": W, "height": H, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/faces-walk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    if face {
        s.models.set_face(Some(Arc::new(Bright)));
    }
    (s, clip)
}

/// The Face Blur instance's parameters at comp time `t`, and the layer time there.
fn params_at(s: &Session, clip: LayerId, t: f64) -> (effectcraft_effects::Params, f64) {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let l = comp.layer(clip).unwrap();
    let g = l.effects().unwrap().groups().find(|g| matches!(&g.kind, GroupKind::Effect { effect } if effect == fx::ID)).unwrap();
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::from_seconds_f64(t));
    (effectcraft_effects::flatten_params(g, &mut |pr| ctx.value(l, pr)), l.layer_time(Tick::from_seconds_f64(t)).seconds())
}

/// The tracked face's centre (fraction of the width) at comp time `t`.
fn tracked_x(s: &Session, clip: LayerId, t: f64) -> Option<f64> {
    let (params, lt) = params_at(s, clip, t);
    let r = fx::tracks(&params)?.at(lt);
    r.first().map(|r| f64::from(r.b[0] + r.b[2]) * 0.5)
}

/// The effect run on the source frame shown at comp time `t`.
fn rendered(s: &Session, clip: LayerId, t: f64) -> (Image, Image) {
    let (params, lt) = params_at(s, clip, t);
    let src = frame_at(lt);
    let spec = effectcraft_effects::find(fx::ID).unwrap();
    let ctx = EffectCtx { params: &params, time: lt, layer_size: [W as f64, H as f64], seed: 1, adjustment: false, env: EffectEnv::default() };
    let out = effectcraft_effects::apply(spec, &ctx, Buf { img: src.clone(), offset: [0.0; 2], scale: 1.0, draw_scale: 1.0 });
    (src, out.img)
}

#[test]
fn without_a_face_model_the_effect_is_added_and_says_what_it_needs() {
    let (mut s, clip) = session(false);
    let r = s.execute("layer.autoFaceBlur", json!({"layers": [clip.0], "wait": true})).unwrap();
    assert_eq!(r["faceModel"], false, "{r}");
    assert_eq!(r["blurred"][0]["analysis"]["needsModel"], true, "{r}");
    let info = s.execute("faceblur.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["analyzed"], false, "{info}");
    assert_eq!(info["faceModel"], false);
    assert_eq!(info["faces"], json!([]));
    // Not analysed: the picture is untouched.
    let (src, out) = rendered(&s, clip, 1.0);
    assert_eq!(src, out);
    let e = s.execute("faceblur.analyze", json!({"layer": clip.0})).unwrap_err().to_string();
    assert!(e.contains("face model"), "{e}");
    // Running it again reuses the effect.
    s.execute("layer.autoFaceBlur", json!({"layers": [clip.0]})).unwrap();
    let n = s.active_comp().unwrap().layer(clip).unwrap().effects().unwrap().groups().count();
    assert_eq!(n, 1);
}

#[test]
fn bad_params_and_non_clips_are_refused() {
    let (mut s, clip) = session(true);
    for bad in [json!({"rate": 0}), json!({"rate": "fast"}), json!({"maxSide": 10}), json!({"hold": -1}), json!({"hold": "x"})] {
        let mut p = bad.clone();
        p["layers"] = json!([clip.0]);
        assert!(s.execute("layer.autoFaceBlur", p).is_err(), "{bad}");
    }
    assert!(s.execute("layer.autoFaceBlur", json!({"layers": []})).is_err());
    assert!(s.execute("faceblur.setFace", json!({"layer": clip.0, "face": 1, "on": false})).is_err(), "no Face Blur yet");
}

#[test]
fn faces_are_tracked_and_hidden_through_the_clip() {
    let (mut s, clip) = session(true);
    let undo = s.history.undo.len();
    let r = s.execute("layer.autoFaceBlur", json!({"layers": [clip.0], "wait": true})).unwrap();
    assert!(r["blurred"][0]["analysis"]["faces"].as_u64().unwrap() >= 1, "{r}");
    // The finish says how many, and to check before sharing.
    let toast = r["blurred"][0]["analysis"]["toast"].as_str().unwrap_or_default();
    assert!(toast.starts_with("Blurred 1 face. Check the video before sharing"), "{r}");
    // Adding the effect and storing the tracks: two undo steps.
    assert_eq!(s.history.undo.len(), undo + 2);
    let info = s.execute("faceblur.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["analyzed"], true);
    assert_eq!(info["faces"].as_array().unwrap().len(), 1, "one square, one track: {info}");
    assert_eq!(info["stale"], false);
    // Between the samples too, the box follows the square.
    for t in [0.0, 0.53, 1.0, 2.27, 3.9, 4.6] {
        let x = tracked_x(&s, clip, t).unwrap_or(f64::NAN);
        assert!((x - face_x(t)).abs() < 0.03, "t {t}: {x} vs {}", face_x(t));
    }
    // The square is hidden; a far corner is not.
    let (src, out) = rendered(&s, clip, 2.0);
    let (cx, cy) = ((face_x(2.0) * W as f64) as i64, (0.4 * H as f64) as i64);
    assert_ne!(src.get(cx + 10, cy - 10), out.get(cx + 10, cy - 10));
    assert_eq!(src.get(5, 170), out.get(5, 170));
    // Switched off, the face shows; back on, it is hidden again.
    s.execute("faceblur.setFace", json!({"layer": clip.0, "face": 1, "on": false})).unwrap();
    let (src, out) = rendered(&s, clip, 2.0);
    assert_eq!(src, out);
    assert_eq!(s.execute("faceblur.info", json!({"layer": clip.0})).unwrap()["faces"][0]["on"], false);
    s.execute("faceblur.setFace", json!({"layer": clip.0, "face": "all", "on": true})).unwrap();
    let (src, out) = rendered(&s, clip, 2.0);
    assert_ne!(src, out);
    assert!(s.execute("faceblur.setFace", json!({"layer": clip.0, "face": 99, "on": false})).is_err());
    // A trim keeps the tracks (they are in layer time).
    s.execute("clip.trim", json!({"layers": [clip.0], "edge": "in", "delta": 0.5})).unwrap();
    let info = s.execute("faceblur.info", json!({"layer": clip.0})).unwrap();
    assert_eq!((info["stale"].clone(), info["partial"].clone()), (json!(false), json!(false)), "{info}");
}

#[test]
fn a_sped_up_trimmed_clip_follows_source_time() {
    let (mut s, clip) = session(true);
    let cid = s.active_comp_id().unwrap();
    // Twice as fast, starting 1 s into the clip (0.5 s of comp time trimmed off the front).
    s.edit("Speed", None, |p, _| {
        effectcraft_engine::test_support::layer_mut(p, cid, clip)?.stretch = 50.0;
        Ok(())
    })
    .unwrap();
    s.execute("clip.trim", json!({"layers": [clip.0], "edge": "in", "delta": 0.5})).unwrap();
    s.execute("layer.autoFaceBlur", json!({"layers": [clip.0], "wait": true, "rate": 15, "maxSide": 160})).unwrap();
    let l = s.active_comp().unwrap().layer(clip).unwrap().clone();
    let lt = |t: f64| l.layer_time(Tick::from_seconds_f64(t)).seconds();
    assert!((lt(2.2) - lt(1.0) - 2.4).abs() < 0.05, "the layer runs at twice the comp's speed");
    for t in [0.6, 1.0, 1.7, 2.2] {
        let lt = lt(t);
        let x = tracked_x(&s, clip, t).unwrap_or(f64::NAN);
        assert!((x - face_x(lt)).abs() < 0.04, "comp {t}: {x} vs {}", face_x(lt));
    }
}

#[test]
fn set_tracks_stores_and_refuses_bad_ones() {
    let (mut s, clip) = session(false);
    s.execute("layer.autoFaceBlur", json!({"layers": [clip.0], "analyze": false})).unwrap();
    let tracks =
        json!({"w": W, "h": H, "step": 0.1, "range": [0.0, 2.0], "tracks": [{"id": 1, "keys": [[0.0, 0.4, 0.3, 0.5, 0.5, 0], [2.0, 0.4, 0.3, 0.5, 0.5, 0]]}]});
    s.execute("faceblur.setTracks", json!({"layer": clip.0, "tracks": tracks})).unwrap();
    let info = s.execute("faceblur.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["faces"].as_array().unwrap().len(), 1, "{info}");
    assert!(tracked_x(&s, clip, 1.0).is_some_and(|x| (x - 0.45).abs() < 1e-3));
    assert!(s.execute("faceblur.setTracks", json!({"layer": clip.0, "tracks": "garbage"})).is_err());
    assert!(s.execute("faceblur.setTracks", json!({"layer": clip.0})).is_err());
}

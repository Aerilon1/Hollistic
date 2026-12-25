//! Layer ▸ Auto Reframe — a 16:9 clip in a 9:16 sequence follows its subject; Bake
//! writes the same framing as Anchor Point keys; Un-bake restores it.

use std::sync::Arc;

use effectcraft_keyframe::Value as KV;
use effectcraft_project::{Footage, FootageKind, ItemId, Layer, LayerId};
use effectcraft_render::{FootageSource, Image};
use effectcraft_segment::face::{Face, FaceModel, Topology};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

const W: u32 = 320;
const H: u32 = 180;

/// Where the bright "face" is across the frame at media time `t`: still at 0.25 for 1.5 s,
/// walks to 0.75 by 3.5 s, still after.
fn face_x(t: f64) -> f64 {
    if t < 1.5 {
        0.25
    } else if t < 3.5 {
        0.25 + (t - 1.5) / 2.0 * 0.5
    } else {
        0.75
    }
}

/// Dark frames with a bright 24 px square at `face_x`.
struct Walk;
impl FootageSource for Walk {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let cx = (face_x(t.seconds()) * W as f64) as i64;
        let cy = (0.35 * H as f64) as i64;
        let mut img = Image::new(W, H);
        for y in 0..H as i64 {
            for x in 0..W as i64 {
                let on = (x - cx).abs() < 12 && (y - cy).abs() < 12;
                let v = if on { 0.95 } else { 0.1 };
                img.data[(y * W as i64 + x) as usize] = [v, v, v, 1.0];
            }
        }
        Some(Arc::new(img))
    }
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
    fn detect_all(&self, rgb: &[[f32; 3]], w: usize, h: usize) -> effectcraft_segment::Result<Vec<([f32; 4], f32)>> {
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for (i, p) in rgb.iter().enumerate() {
            if p[0] > 0.5 {
                let (x, y) = ((i % w) as f32, (i / w) as f32);
                b = [b[0].min(x), b[1].min(y), b[2].max(x + 1.0), b[3].max(y + 1.0)];
            }
        }
        let _ = h;
        Ok(if b[2] > b[0] { vec![(b, 0.95)] } else { vec![] })
    }
}

fn vertical(face: bool) -> (Session, LayerId) {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Vertical", "width": 180, "height": 320, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-walk.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    if face {
        s.models.set_face(Some(Arc::new(Bright)));
    }
    (s, clip)
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

fn vec3(l: &Layer, path: &str) -> [f64; 3] {
    match &l.props.prop(path).unwrap().value {
        KV::Vec3(v) => *v,
        _ => [f64::NAN; 3],
    }
}

/// The window centre (fraction of the source width) the effect frames at comp time `t`.
fn framed_x(s: &Session, id: LayerId, t: f64) -> f64 {
    let cid = s.active_comp_id().unwrap();
    let comp = s.project.comp(cid).unwrap();
    let l = comp.layer(id).unwrap();
    let g = l
        .effects()
        .unwrap()
        .groups()
        .find(|g| matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == effectcraft_effects::autoreframe::ID))
        .unwrap();
    let ctx = effectcraft_render::EvalCtx::new(&s.project, cid, comp, Tick::from_seconds_f64(t));
    let params = effectcraft_effects::flatten_params(g, &mut |pr| ctx.value(l, pr));
    let d = effectcraft_effects::autoreframe::shift(&params, [W as f64, H as f64], l.layer_time(Tick::from_seconds_f64(t)).seconds()).unwrap();
    0.5 - d[0] / W as f64
}

#[test]
fn auto_reframe_fills_the_comp_and_follows_the_face() {
    let (mut s, clip) = vertical(true);
    let undo = s.history.undo.len();
    let r = s.execute("layer.autoReframe", json!({"layers": [clip.0], "wait": true})).unwrap();
    assert!(r["reframed"][0]["analysis"]["framesWithFaces"].as_u64().unwrap() > 50, "{r}");
    // The finish says so (the toast was empty).
    assert_eq!(r["reframed"][0]["analysis"]["toast"], effectcraft_engine::cmd::reframe::REFRAMED, "{r}");
    // The setup and the analysis: one undo step each.
    assert_eq!(s.history.undo.len(), undo + 2, "{:?}", s.history.undo.iter().map(|u| &u.0).collect::<Vec<_>>());
    let l = layer(&s, clip);
    // Filled to the comp's height (320 / 180), centred.
    let sc = vec3(&l, "transform/scale");
    assert!((sc[0] - 320.0 / 180.0 * 100.0).abs() < 1e-6, "{sc:?}");
    assert_eq!(vec3(&l, "transform/position"), [90.0, 160.0, 0.0]);
    // Still on the left, a pan, still on the right.
    let (a, b, c) = (framed_x(&s, clip, 0.5), framed_x(&s, clip, 2.5), framed_x(&s, clip, 4.5));
    let half = 180.0 / 320.0 * 180.0 / 320.0 / 2.0;
    assert!((a - 0.25).abs() < half && (c - 0.75).abs() < half, "{a} {b} {c}");
    assert!(a < b && b < c, "{a} {b} {c}");
    assert!((framed_x(&s, clip, 0.2) - a).abs() < 1e-9, "holds while the face is still");
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["analyzed"], true);
    assert_eq!(info["partial"], false);
    assert_eq!(info["stale"], false, "{info}");

    // The rendered frame: the face sits mid-frame, at the start and at the end of the walk.
    let cid = s.active_comp_id().unwrap();
    for t in [0.5, 4.5] {
        let img = s.render(cid, Tick::from_seconds_f64(t), Default::default());
        let (mut sx, mut n) = (0.0, 0.0);
        for (i, p) in img.data.iter().enumerate() {
            if p[0] > 0.5 {
                sx += (i % img.width as usize) as f64;
                n += 1.0;
            }
        }
        assert!(n > 0.0, "the face is in the frame at {t}");
        let x = sx / n / img.width as f64;
        assert!((x - 0.5).abs() < 0.2, "face at {x} of the frame at {t}");
    }
    // Bake: Anchor Point keys that frame the same, the effect off; a handful of keys.
    let before: Vec<f64> = [0.5, 2.5, 4.5].iter().map(|t| framed_x(&s, clip, *t)).collect();
    let r = s.execute("reframe.bake", json!({"layer": clip.0})).unwrap();
    let n = r["keys"].as_u64().unwrap();
    assert!((2..=40).contains(&n), "{r}");
    let l = layer(&s, clip);
    let fx = l.effects().unwrap().groups().next().unwrap();
    assert!(!fx.enabled);
    let anchor = l.props.prop("transform/anchor").unwrap();
    for (t, want) in [0.5, 2.5, 4.5].iter().zip(before) {
        let lt = Tick::from_seconds_f64(*t);
        let v = match anchor.value_at(lt) {
            KV::Vec3(v) => v[0],
            _ => f64::NAN,
        };
        assert!((v / W as f64 - want).abs() < 0.01, "at {t}: anchor {v} vs window {want}");
    }
    // Un-bake: back to the effect.
    s.execute("reframe.unbake", json!({"layer": clip.0})).unwrap();
    let l = layer(&s, clip);
    assert!(l.props.prop("transform/anchor").unwrap().keys.is_empty());
    assert_eq!(vec3(&l, "transform/anchor"), [160.0, 90.0, 0.0]);
    assert!(l.effects().unwrap().groups().next().unwrap().enabled);
}

#[test]
fn without_a_face_model_it_follows_motion_and_trims_keep_the_analysis() {
    let (mut s, clip) = vertical(false);
    let r = s.execute("layer.autoReframe", json!({"layers": [clip.0], "wait": true})).unwrap();
    // It says what is missing, by the components catalog's id (the download button's).
    assert_eq!(r["missing"]["component"], "faces", "{r}");
    let msg = r["missing"]["message"].as_str().unwrap_or_default();
    assert_eq!(effectcraft_components::component_in_message(msg).map(|c| c.id), Some("faces"), "{msg}");
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["faces"], false);
    assert_eq!(info["missing"]["component"], "faces");
    // A plain centre crop, chosen knowingly, says nothing (on a clip of its own: a clip that
    // already has Auto Reframe is left alone and changed from Effect Controls).
    let (mut s2, clip2) = vertical(false);
    let centre = s2.execute("layer.autoReframe", json!({"layers": [clip2.0], "subject": "centre", "analyze": false})).unwrap();
    assert!(centre.get("missing").is_none(), "{centre}");
    // The moving square is the motion: the window moves right during the walk.
    assert!(framed_x(&s, clip, 3.3) > framed_x(&s, clip, 1.6) + 0.05, "{} {}", framed_x(&s, clip, 1.6), framed_x(&s, clip, 3.3));
    // A trim keeps the analysis valid.
    s.execute("clip.trim", json!({"layers": [clip.0], "edge": "in", "delta": 0.5})).unwrap();
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["stale"], false);
    assert_eq!(info["partial"], false);
    // So does a move (the analysis is in layer time).
    s.execute("clip.move", json!({"layers": [clip.0], "delta": 1.0})).unwrap();
    assert_eq!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["stale"], false);
}

#[test]
fn reversed_clips_are_refused() {
    let (mut s, clip) = vertical(false);
    let cid = s.active_comp_id().unwrap();
    s.edit("Reverse", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, clip)?;
        l.stretch = -l.stretch;
        Ok(())
    })
    .unwrap();
    let e = s.execute("layer.autoReframe", json!({"layers": [clip.0]})).unwrap_err().to_string();
    assert!(e.contains("reverse"), "{e}");
}

#[test]
fn matching_clips_are_skipped_and_errors_explain_why() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Wide", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap();
    let e = s.execute("layer.autoReframe", json!({"layers": [clip]})).unwrap_err().to_string();
    assert!(e.contains("already has the target aspect"), "{e}");
    // A square target works on the same clip.
    let r = s.execute("layer.autoReframe", json!({"layers": [clip], "aspect": "1:1", "analyze": false})).unwrap();
    assert_eq!(r["reframed"].as_array().unwrap().len(), 1);
    let e = s.execute("reframe.bake", json!({"layer": clip})).unwrap_err().to_string();
    assert!(e.contains("analyse"), "{e}");
}

/// A clip stretched while its analysis ran gets the analysis marked out of date (it
/// was stamped with the clip's state when it finished, so it looked current).
#[test]
fn an_analysis_of_a_clip_changed_meanwhile_is_stale() {
    let (mut s, clip) = vertical(false);
    s.execute("layer.autoReframe", json!({"layers": [clip.0]})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.edit("Stretch", None, |p, _| {
        effectcraft_engine::test_support::layer_mut(p, cid, clip)?.stretch = 50.0;
        Ok(())
    })
    .unwrap();
    s.wait_jobs();
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["analyzed"], true, "{info}");
    assert_eq!(info["stale"], true, "{info}");
}

/// `reframe.setAnalysis` stores an analysis made elsewhere (object or JSON text,
/// one undo step, refused when malformed) and `reframe.analyze` analyses an existing effect again.
#[test]
fn set_analysis_and_analyze_again() {
    let (mut s, clip) = vertical(false);
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "analyze": false})).unwrap();
    assert_eq!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["analyzed"], false);
    // The face on the right for the whole clip.
    let frames: Vec<serde_json::Value> = (0..=50).map(|i| json!({"t": i as f64 * 0.1, "faces": [{"b": [0.7, 0.3, 0.8, 0.4], "s": 0.9}]})).collect();
    let undo = s.history.undo.len();
    let r = s.execute("reframe.setAnalysis", json!({"layer": clip.0, "analysis": {"w": W, "h": H, "frames": frames, "faces": true}})).unwrap();
    assert_eq!(r["framesWithFaces"], 51, "{r}");
    assert_eq!(s.history.undo.len(), undo + 1);
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!((info["analyzed"].clone(), info["stale"].clone(), info["faces"].clone()), (json!(true), json!(false), json!(true)), "{info}");
    assert!(framed_x(&s, clip, 2.0) > 0.6, "{}", framed_x(&s, clip, 2.0));
    // As JSON text too; malformed ones are refused and change nothing.
    let text = json!({"w": W, "h": H, "frames": [{"t": 0.0}, {"t": 5.0}]}).to_string();
    let r = s.execute("reframe.setAnalysis", json!({"layer": clip.0, "analysis": text})).unwrap();
    assert_eq!(r["frames"], 2);
    let n = s.history.undo.len();
    for bad in [json!({"frames": 3}), json!("not json"), serde_json::Value::Null] {
        let e = s.execute("reframe.setAnalysis", json!({"layer": clip.0, "analysis": bad})).unwrap_err().to_string();
        assert!(e.contains("analysis"), "{e}");
    }
    assert_eq!(s.history.undo.len(), n);
    // Analyze again: the clip's own frames replace the stored analysis.
    let r = s.execute("reframe.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert!(r["frames"].as_u64().unwrap() > 50, "{r}");
    assert_eq!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["faces"], false);
    // No Auto Reframe on a layer: both refuse.
    let cid = s.active_comp_id().unwrap();
    s.edit("Remove", None, |p, _| {
        effectcraft_engine::test_support::layer_mut(p, cid, clip)?
            .props
            .children
            .retain(|c| !matches!(c, effectcraft_project::Node::Group(g) if g.match_id == "effects"));
        Ok(())
    })
    .unwrap();
    assert!(s.execute("reframe.analyze", json!({"layer": clip.0})).is_err());
}

/// A source that holds its frames back until released (so an analysis stays running).
struct Gated(Arc<std::sync::atomic::AtomicBool>);
impl FootageSource for Gated {
    fn frame(&self, id: ItemId, f: &Footage, t: Tick) -> Option<Arc<Image>> {
        let start = std::time::Instant::now();
        while !self.0.load(std::sync::atomic::Ordering::SeqCst) && start.elapsed().as_secs() < 20 {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        Walk.frame(id, f, t)
    }
}

/// `reframe.info` said "running" for every Auto Reframe while any analysis ran (the
/// header of an idle clip showed "Analyzing…" and blocked its Analyze button).
#[test]
fn running_is_the_effects_own_analysis() {
    let open = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut s = Session { footage: Arc::new(Gated(open.clone())), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Vertical", "width": 180, "height": 320, "frameRate": 30, "duration": 10})).unwrap();
    let mut clips = vec![];
    for (i, name) in ["/m/reframe-a.mp4", "/m/reframe-b.mp4"].into_iter().enumerate() {
        let item = s.execute("file.import", json!({"paths": [name]})).unwrap()["items"][0].as_u64().unwrap();
        let clip = s.execute("clip.add", json!({"item": item, "lane": i, "time": 0})).unwrap()["layer"].as_u64().unwrap();
        s.execute("layer.autoReframe", json!({"layers": [clip], "analyze": false})).unwrap();
        clips.push(clip);
    }
    s.execute("reframe.analyze", json!({"layer": clips[0]})).unwrap();
    let running = |s: &mut Session, clip: u64| s.execute("reframe.info", json!({"layer": clip})).unwrap()["running"].clone();
    assert_eq!(running(&mut s, clips[0]), true, "the clip being analysed");
    assert_eq!(running(&mut s, clips[1]), false, "the other clip is idle");
    open.store(true, std::sync::atomic::Ordering::SeqCst);
    s.wait_jobs();
    assert_eq!(running(&mut s, clips[0]), false);
}

/// Pixel Motion Blur (any Time effect) added to a reframed clip goes above Auto Reframe:
/// time effects read the layer's source, so after it they dropped the reframe (the clip showed
/// its whole 16:9 frame again). Other effects still go to the end.
#[test]
fn time_effects_go_above_auto_reframe() {
    let (mut s, clip) = vertical(false);
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "wait": true})).unwrap();
    s.execute("effect.apply", json!({"layers": [clip.0], "effect": "ec.time.pixelmotionblur"})).unwrap();
    s.execute("effect.apply", json!({"layers": [clip.0], "effect": "ec.time.echo"})).unwrap();
    s.execute("effect.apply", json!({"layers": [clip.0], "effect": "Gaussian Blur"})).unwrap();
    let ids: Vec<String> = layer(&s, clip).effects().unwrap().groups().map(|g| g.match_id.clone()).collect();
    let at = |id: &str| ids.iter().position(|x| x == id).unwrap_or_else(|| panic!("{id} in {ids:?}"));
    assert!(at("ec.time.pixelmotionblur") < at("ec.time.echo"), "{ids:?}");
    assert!(at("ec.time.echo") < at(effectcraft_effects::autoreframe::ID), "{ids:?}");
    assert_eq!(ids.last().map(String::as_str), Some(effectcraft_effects::lookup("Gaussian Blur").unwrap().id), "{ids:?}");
}

/// Where the bright square is across a long 1920 × 1080 source at media time `t`: the
/// slice the clip shows (from 1756.9 s) walks from 0.2 to 0.8 of the width.
fn long_x(t: f64) -> f64 {
    (0.2 + (t - 1756.9) * 0.012).clamp(0.2, 0.8)
}

/// A 47-minute 1920 × 1080 clip: dark frames with a bright 60 px square at `long_x`.
struct LongWalk;
impl FootageSource for LongWalk {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let (w, h) = (1920i64, 1080i64);
        let cx = (long_x(t.seconds()) * w as f64) as i64;
        let cy = (0.35 * h as f64) as i64;
        let mut img = Image::new(w as u32, h as u32);
        for y in 0..h {
            for x in 0..w {
                let on = (x - cx).abs() < 30 && (y - cy).abs() < 30;
                let v = if on { 0.95 } else { 0.1 };
                img.data[(y * w + x) as usize] = [v, v, v, 1.0];
            }
        }
        Some(Arc::new(img))
    }
}

struct LongMedia;
impl effectcraft_engine::Importer for LongMedia {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Video,
            width: 1920,
            height: 1080,
            frame_rate: FrameRate::FPS_23_976,
            duration: Tick::from_seconds_f64(2820.0),
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

/// The bright square's centre (comp pixels, x) in a rendered frame.
fn bright_x(img: &Image) -> Option<f64> {
    let (mut sx, mut n) = (0.0, 0.0);
    for (i, p) in img.data.iter().enumerate() {
        if p[0] > 0.5 {
            sx += (i % img.width as usize) as f64 + 0.5;
            n += 1.0;
        }
    }
    (n > 0.0).then(|| sx / n)
}

/// The live Auto Reframe effect frames its subject exactly as its bake does
/// for the shape of the user's project (a 1920 × 1080 slice of a long file, start time
/// −1756.9 s, Scale 177.78 % in a 1080 × 1920 comp): the analysis is in layer seconds
/// (~1755-1823 here), looked up at the layer time on both paths.
#[test]
fn live_auto_reframe_frames_like_its_bake_with_a_large_negative_start_time() {
    let mut s = Session { footage: Arc::new(LongWalk), importer: Some(Arc::new(LongMedia)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Vertical", "width": 1080, "height": 1920, "frameRate": 60, "duration": 70})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/long-slice.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    let cid = s.active_comp_id().unwrap();
    s.edit("Slice", None, |p, _| {
        let l = effectcraft_engine::test_support::layer_mut(p, cid, clip)?;
        l.start_time = Tick::from_seconds_f64(-1756.9);
        l.in_point = Tick::ZERO;
        l.out_point = Tick::from_seconds_f64(64.6);
        Ok(())
    })
    .unwrap();
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "analyze": false})).unwrap();
    let sc = vec3(&layer(&s, clip), "transform/scale");
    assert!((sc[0] - 1920.0 / 1080.0 * 100.0).abs() < 1e-6, "{sc:?}");
    // The analysis a detector would give: the square, every 1/15 s over the slice and its handles.
    let frames: Vec<serde_json::Value> = (0..=(68 * 15))
        .map(|i| {
            let t = 1754.9 + i as f64 / 15.0;
            let x = long_x(t);
            json!({"t": t, "faces": [{"b": [x - 30.0 / 1920.0, 0.35 - 30.0 / 1080.0, x + 30.0 / 1920.0, 0.35 + 30.0 / 1080.0], "s": 0.95}]})
        })
        .collect();
    s.execute("reframe.setAnalysis", json!({"layer": clip.0, "analysis": {"w": 1920, "h": 1080, "frames": frames, "faces": true}})).unwrap();
    assert_eq!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["stale"], false);
    let times = [1.0, 8.0, 20.0, 30.0, 50.0];
    let live: Vec<f64> = times
        .iter()
        .map(|t| bright_x(&s.render(cid, Tick::from_seconds_f64(*t), Default::default())).unwrap_or_else(|| panic!("the square is in the live frame at {t}")))
        .collect();
    // The square walks across the source; the window keeps it inside the 1080 px comp.
    for (t, x) in times.iter().zip(&live) {
        assert!((100.0..980.0).contains(x), "live: the square at {x} px at {t} s");
    }
    s.execute("reframe.bake", json!({"layer": clip.0})).unwrap();
    for (t, want) in times.iter().zip(&live) {
        let x = bright_x(&s.render(cid, Tick::from_seconds_f64(*t), Default::default())).unwrap_or_else(|| panic!("the square is in the baked frame at {t}"));
        assert!((x - want).abs() <= 2.0, "at {t} s: live {want} px, baked {x} px");
    }
}

/// "Faces" without a face model says so (`reframe.info`'s note, the
/// header's status) and follows Auto (what moves) instead of holding the centre; with a face
/// model there is no note.
#[test]
fn faces_without_a_face_model_follow_auto_with_a_note() {
    let (mut s, clip) = vertical(false);
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "subject": "faces", "wait": true})).unwrap();
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    let note = info["note"].as_str().unwrap_or_default();
    assert!(note.contains("Faces needs a face model"), "{info}");
    assert!(framed_x(&s, clip, 3.3) > framed_x(&s, clip, 1.6) + 0.05, "{} {}", framed_x(&s, clip, 1.6), framed_x(&s, clip, 3.3));
    // The face model loaded after that analysis: Analyze again.
    s.models.set_face(Some(Arc::new(Bright)));
    let note = s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["note"].as_str().unwrap_or_default().to_string();
    assert!(note.contains("Analyze again"), "{note}");
    let (mut s, clip) = vertical(true);
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "subject": "faces", "wait": true})).unwrap();
    assert!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["note"].is_null());
    // Analysed with faces, the face model unloaded later: it still follows
    // the analysed faces, so no "following Auto" note.
    s.models.set_face(None);
    assert!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["note"].is_null());
}

/// `makeSequence` gives a 16:9 sequence the target aspect, then reframes, in one undo step.
#[test]
fn make_sequence_resizes_then_reframes_in_one_step() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Wide", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    // Without it the same call refuses.
    assert!(s.execute("layer.autoReframe", json!({"scope": "all"})).is_err());
    assert!(s.execute("layer.autoReframe", json!({"scope": "all", "makeSequence": "7:3"})).is_err());
    let steps = s.history.undo.len();
    let r = s.execute("layer.autoReframe", json!({"scope": "all", "makeSequence": "9:16", "analyze": false})).unwrap();
    assert_eq!(r["reframed"].as_array().unwrap().len(), 1);
    let c = s.active_comp().unwrap();
    assert_eq!((c.width, c.height), (180, 320));
    assert!((vec3(&layer(&s, clip), "transform/scale")[0] - 320.0 / 180.0 * 100.0).abs() < 0.1);
    assert_eq!(s.history.undo.len(), steps + 1);
    s.execute("edit.undo", json!({})).unwrap();
    let c = s.active_comp().unwrap();
    assert_eq!((c.width, c.height), (320, 180));
}

/// `makeSequence` on a sequence that already has the aspect records no
/// resize step, so its refusal must not undo the edit before it.
#[test]
fn make_sequence_refused_on_the_right_aspect_keeps_the_previous_edit() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Tall", "width": 180, "height": 320, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let clip = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("layer.autoReframe", json!({"scope": "all", "analyze": false})).unwrap();
    let steps = s.history.undo.len();
    let before = s.project.clone();
    assert!(s.execute("layer.autoReframe", json!({"scope": "all", "makeSequence": "9:16", "analyze": false})).is_err(), "already reframed");
    assert_eq!(s.history.undo.len(), steps, "the earlier Auto Reframe is still done");
    assert!(Arc::ptr_eq(&s.project, &before));
    assert!(layer(&s, clip).effects().is_some_and(|f| f.groups().next().is_some()), "and its effect stays");
}

/// (the Clip menu, and Auto Reframe in the AI menu too) — the Auto
/// Reframe rows, with a Make Sequence row for each social aspect.
#[test]
fn the_layer_menu_makes_the_sequence_each_social_aspect() {
    use effectcraft_engine::menus::{MenuNode, TREE, parse};
    let tree = parse(TREE, false).unwrap();
    let sub = |nodes: &[MenuNode], name: &str| -> Vec<MenuNode> {
        nodes
            .iter()
            .find_map(|n| match n {
                MenuNode::Submenu { label, children } if label == name => Some(children.clone()),
                _ => None,
            })
            .unwrap_or_else(|| panic!("no {name} submenu"))
    };
    let layer = sub(&tree, "Clip");
    assert!(layer.iter().any(|n| matches!(n, MenuNode::Item(e) if e.label == "Auto Reframe")));
    assert!(sub(&tree, "AI").iter().any(|n| matches!(n, MenuNode::Item(e) if e.label == "Auto Reframe" && e.command == "layer.autoReframe")));
    let rows: Vec<(String, String)> = sub(&layer, "Reframe to New Timeline")
        .iter()
        .filter_map(|n| match n {
            MenuNode::Item(e) => Some((e.command.clone(), e.params["makeSequence"].as_str().unwrap_or("").to_string())),
            _ => None,
        })
        .collect();
    let want = ["9:16", "1:1", "4:5"].map(|a| ("layer.autoReframe".to_string(), a.to_string()));
    assert_eq!(rows, want);
}

/// The clip at a relative path (as an agent imports it) gets analysed; saved and
/// opened again (which resolves the path), its analysis isn't stale. Neither is one an older
/// build keyed with the path (migrated on open), nor the AI Object Detection key.
#[test]
fn an_opened_project_keeps_its_reframe_analysis_current() {
    use effectcraft_effects::autoreframe::{ANALYSIS_KEY, ID};
    let (mut s, clip) = vertical(false);
    let cid = s.active_comp_id().unwrap();
    s.edit("Relative", None, |p, _| {
        for it in p.items.values_mut() {
            if let effectcraft_project::ItemKind::Footage(f) = &mut it.kind {
                f.path = "media/reframe-walk.mp4".into();
            }
        }
        Ok(())
    })
    .unwrap();
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "wait": true})).unwrap();
    assert_eq!(s.execute("reframe.info", json!({"layer": clip.0})).unwrap()["stale"], false);
    let dir = std::env::temp_dir().join("effectcraft-2444").join("reframe");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("vertical.ecproj").to_string_lossy().into_owned();
    s.execute("file.saveAs", json!({"path": file})).unwrap();
    s.execute("file.open", json!({"path": file})).unwrap();
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["analyzed"], true, "{info}");
    assert_eq!(info["stale"], false, "the path was resolved, the frames are the same: {info}");
    // A key an older build made (with the stored path).
    s.edit("Relative again", None, |p, _| {
        for it in p.items.values_mut() {
            if let effectcraft_project::ItemKind::Footage(f) = &mut it.kind {
                f.path = "media/reframe-walk.mp4".into();
            }
        }
        Ok(())
    })
    .unwrap();
    let l = s.project.comp(cid).unwrap().layer(clip).unwrap();
    let old = effectcraft_cuts::reframe::old_key(&s.project, cid, l);
    let uid = l.effects().unwrap().groups().find(|g| matches!(&g.kind, effectcraft_project::GroupKind::Effect { effect } if effect == ID)).unwrap().uid;
    let g = std::sync::Arc::make_mut(&mut s.project).comp_mut(cid).unwrap().layer_mut(clip).unwrap().props.find_group_mut(uid).unwrap();
    g.get_mut(ANALYSIS_KEY).unwrap().value = KV::Str(old);
    s.execute("file.saveAs", json!({"path": file})).unwrap();
    s.execute("file.open", json!({"path": file})).unwrap();
    let info = s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    assert_eq!(info["stale"], false, "an older key is migrated on open: {info}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The Scale of every piece of the clip, in time order.
fn piece_scales(s: &Session) -> Vec<f64> {
    let mut v: Vec<(Tick, f64)> =
        s.active_comp().unwrap().layers.iter().filter(|l| l.has_video()).map(|l| (l.in_point, vec3(l, "transform/scale")[0])).collect();
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|x| x.1).collect()
}

/// Remove Silence's Punch-in join scales every second piece by 1.08; Auto Reframe
/// set one absolute fill scale on every piece, so the punch-ins were gone. They keep their 1.08
/// over the fill now, and a second reframe changes nothing.
#[test]
fn auto_reframe_keeps_the_punch_ins() {
    let (mut s, _) = vertical(false);
    s.execute("edit.applyCuts", json!({"ranges": [[1.0, 1.5], [2.5, 3.0]], "join": "punchIn"})).unwrap();
    let before = piece_scales(&s);
    assert_eq!(before.len(), 3, "{before:?}");
    assert!((before[1] / before[0] - 1.08).abs() < 1e-9, "{before:?}");
    s.execute("layer.autoReframe", json!({"scope": "all", "analyze": false})).unwrap();
    let k = 320.0 / 180.0 * 100.0;
    let after = piece_scales(&s);
    assert!((after[0] - k).abs() < 1e-6 && (after[2] - k).abs() < 1e-6, "{after:?}");
    assert!((after[1] / after[0] - 1.08).abs() < 1e-9, "the punch-in stays: {after:?}");
    // Again: nothing compounds.
    let _ = s.execute("layer.autoReframe", json!({"scope": "all", "analyze": false}));
    assert_eq!(piece_scales(&s), after);
}

/// The same through Make Sequence on a 16:9 sequence (the clips were added at 100 %).
#[test]
fn make_sequence_keeps_the_punch_ins() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Wide", "width": 320, "height": 180, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("edit.applyCuts", json!({"ranges": [[1.0, 1.5], [2.5, 3.0]], "join": "punchIn"})).unwrap();
    assert_eq!(piece_scales(&s), [100.0, 108.0, 100.0]);
    s.execute("layer.autoReframe", json!({"scope": "all", "makeSequence": "9:16", "analyze": false})).unwrap();
    let after = piece_scales(&s);
    let k = 320.0 / 180.0 * 100.0;
    assert!((after[0] - k).abs() < 1e-6 && (after[1] / after[0] - 1.08).abs() < 1e-9, "{after:?}");
}

/// A Scale set by hand below the clip's base (80 % of a clip added at Fit,
/// read as 100 % zoomed out) still fills the frame: the zoom kept is never under 1.
#[test]
fn a_clip_scaled_down_by_hand_still_fills_the_frame() {
    let (mut s, clip) = vertical(false);
    s.execute("prop.set", json!({"layer": clip.0, "path": "transform/scale", "value": [80.0, 80.0, 100.0]})).unwrap();
    s.execute("layer.autoReframe", json!({"scope": "all", "analyze": false})).unwrap();
    let k = 320.0 / 180.0 * 100.0;
    assert!((vec3(&layer(&s, clip), "transform/scale")[0] - k).abs() < 1e-6, "{:?}", vec3(&layer(&s, clip), "transform/scale"));
}

/// Make Sequence reads the zoom against the size the clips were added at,
/// not the new one: a clip twice the sequence's size came in at Fit (50 %), and against the
/// 9:16 size 50 % sat between that size's Fit and Fill (the punch-in became a zoom-out).
#[test]
fn make_sequence_reads_the_zoom_against_the_old_size() {
    let mut s = Session { footage: Arc::new(Walk), importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Small", "width": 160, "height": 90, "frameRate": 30, "duration": 10})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-big.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": item, "lane": 0, "time": 0})).unwrap();
    s.execute("edit.applyCuts", json!({"ranges": [[1.0, 1.5], [2.5, 3.0]], "join": "punchIn"})).unwrap();
    let before = piece_scales(&s);
    assert!((before[0] - 50.0).abs() < 1e-6 && (before[1] / before[0] - 1.08).abs() < 1e-9, "{before:?}");
    s.execute("layer.autoReframe", json!({"scope": "all", "makeSequence": "9:16", "analyze": false})).unwrap();
    let after = piece_scales(&s);
    let k = 160.0 / 180.0 * 100.0;
    assert!((after[0] - k).abs() < 1e-6 && (after[2] - k).abs() < 1e-6, "{after:?}");
    assert!((after[1] / after[0] - 1.08).abs() < 1e-9, "the punch-in stays: {after:?}");
}

/// Auto Reframe over two layers whose second fails (a malformed layer
/// without an `effects` group: `effect.apply` refuses it) takes the whole command back: before, the
/// first layer kept its effect and framing as separate undo steps.
#[test]
fn a_failed_second_layer_rolls_auto_reframe_back() {
    let (mut s, a) = vertical(false);
    let item = s.execute("file.import", json!({"paths": ["/m/reframe-walk-2.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    let b = LayerId(s.execute("clip.add", json!({"item": item, "lane": 1, "time": 0})).unwrap()["layer"].as_u64().unwrap());
    let cid = s.active_comp_id().unwrap();
    s.edit("strip", None, |p, _| {
        let l = p.comp_mut(cid).unwrap().layer_mut(b).unwrap();
        l.props.children.retain(|c| !matches!(c, effectcraft_project::Node::Group(g) if g.match_id == "effects"));
        Ok(())
    })
    .unwrap();
    assert!(layer(&s, b).effects().is_none());
    let before = s.project.clone();
    let steps = s.history.undo.len();
    let redo = s.history.redo.len();
    let r = s.execute("layer.autoReframe", json!({"layers": [a.0, b.0], "analyze": false}));
    assert!(r.is_err(), "the second layer can't take the effect: {r:?}");
    assert_eq!(*s.project, *before, "the first layer's effect and framing are taken back");
    assert_eq!(s.history.undo.len(), steps, "no undo steps left behind");
    assert_eq!(s.history.redo.len(), redo);
    assert!(layer(&s, a).effects().is_some_and(|f| f.groups().next().is_none()));
}

/// A 9:16 sequence with a red then a blue 16:9 solid clip, both Auto
/// Reframed (not analysed: the window holds the centre) and `kind` between them over 1 s.
fn reframed_transition(kind: &str) -> (Session, LayerId, LayerId) {
    use effectcraft_color::Label;
    use effectcraft_project::{ItemKind, Solid};
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Vertical", "width": 180, "height": 320, "frameRate": 30, "duration": 20})).unwrap();
    let solid = |s: &mut Session, color: [f32; 3]| {
        s.edit("solid", None, |p, _| Ok(p.add_item("solid", Label::Red, None, ItemKind::Solid(Solid { color, width: W, height: H, pixel_aspect: 1.0 }))))
            .unwrap()
    };
    let (red, blue) = (solid(&mut s, [1.0, 0.0, 0.0]), solid(&mut s, [0.0, 0.0, 1.0]));
    let add = |s: &mut Session, item: ItemId, time: f64| {
        LayerId(s.execute("clip.add", json!({"item": item.0, "lane": 0, "time": time})).unwrap()["layer"].as_u64().unwrap())
    };
    let (a, b) = (add(&mut s, red, 0.0), add(&mut s, blue, 5.0));
    s.execute("layer.autoReframe", json!({"layers": [a.0, b.0], "analyze": false})).unwrap();
    s.execute("clip.transition", json!({"layer": b.0, "kind": kind, "direction": "left", "length": 1.0, "curve": "linear"})).unwrap();
    (s, a, b)
}

/// The fractions of the frame at comp time `at` that are mostly red and mostly blue.
fn red_blue(s: &Session, at: Tick) -> (f64, f64) {
    let img = effectcraft_render::render_frame(&s.project, s.active_comp_id().unwrap(), at, 1.0);
    let n = img.data.len() as f64;
    let red = img.data.iter().filter(|p| p[0] > 0.5 && p[2] < 0.5).count() as f64 / n;
    let blue = img.data.iter().filter(|p| p[2] > 0.5 && p[0] < 0.5).count() as f64 / n;
    (red, blue)
}

/// A Push between two Auto-Reframed clips starts with the outgoing clip
/// filling the frame: the effect keeps only its 9:16 window, so the transition moves that window.
/// Before, the incoming clip's whole 16:9 picture came along, already half across the frame on
/// the Push's first frame.
#[test]
fn a_push_between_reframed_clips_starts_on_the_outgoing_clip() {
    let (s, a, b) = reframed_transition("push");
    let (start, end) = (layer(&s, b).in_point, layer(&s, a).out_point);
    let (red, blue) = red_blue(&s, start);
    assert!(red >= 0.95, "the outgoing clip fills the first frame: red {red}, blue {blue}");
    // Half-way the two windows share the frame.
    let (red, blue) = red_blue(&s, Tick(start.0 + (end.0 - start.0) / 2));
    assert!((red - 0.5).abs() < 0.1 && (blue - 0.5).abs() < 0.1, "half-way: red {red}, blue {blue}");
}

/// Zoom In's incoming clip grows from half size under the outgoing one:
/// half-way (× 0.75) its picture is its 9:16 window (135 px of the 180 px frame, centred), not a
/// 16:9 strip across the frame's whole width with the outgoing clip above and below it.
#[test]
fn a_zoom_in_between_reframed_clips_scales_the_window() {
    let (s, a, b) = reframed_transition("zoomIn");
    let (start, end) = (layer(&s, b).in_point, layer(&s, a).out_point);
    let img = effectcraft_render::render_frame(&s.project, s.active_comp_id().unwrap(), Tick(start.0 + (end.0 - start.0) / 2), 1.0);
    let blue_cols = |xs: std::ops::Range<u32>| xs.filter(|&x| (0..img.height).any(|y| img.get(x as i64, y as i64)[2] > 0.02)).count();
    assert_eq!(blue_cols(0..20) + blue_cols(160..180), 0, "the frame's sides show no incoming picture");
    assert_eq!(blue_cols(30..150), 120, "the incoming window shows in the middle");
}

/// Settings ▸ Face Tracking on Classic (Track Face's built-in tracker, which
/// Auto Reframe can't use) left an installed MediaPipe unused: Auto Reframe followed motion and
/// cut talking heads off. It now takes the installed model for itself; Track Face keeps Classic.
/// The weights here are a file of the published size (not the real model): loading it fails its
/// SHA-256 check, so the analysis follows motion and says why.
#[test]
fn auto_reframe_uses_an_installed_face_model_when_track_face_has_classic() {
    use effectcraft_segment::{CLASSICAL, FACE_LANDMARKER, Task};
    let dir = std::env::temp_dir().join(format!("ec-reframe-face-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (mut s, clip) = vertical(false);
    s.models_dir = Some(dir.clone());
    s.execute("layer.autoReframe", json!({"layers": [clip.0], "analyze": false})).unwrap();
    let info = |s: &mut Session| s.execute("reframe.info", json!({"layer": clip.0})).unwrap();
    // Nothing installed: no face model.
    assert!(s.reframe_face().id().is_none());
    let i = info(&mut s);
    assert_eq!((&i["faceModel"], &i["faceModelId"]), (&json!(false), &json!(null)), "{i}");
    // MediaPipe installed, Track Face explicitly set to Classic.
    let f = std::fs::File::create(dir.join(FACE_LANDMARKER.file_name)).unwrap();
    f.set_len(FACE_LANDMARKER.size).unwrap();
    drop(f);
    s.execute("face.model.select", json!({"id": CLASSICAL})).unwrap();
    assert_eq!(s.chosen_model(Task::Face), CLASSICAL);
    assert_eq!(s.reframe_face().id(), Some(FACE_LANDMARKER.id));
    let i = info(&mut s);
    assert_eq!((&i["faceModel"], &i["faceModelId"]), (&json!(true), &json!(FACE_LANDMARKER.id)), "{i}");
    assert_eq!(s.chosen_model(Task::Face), CLASSICAL, "Track Face's choice stays");
    assert!(s.models.face().is_none(), "Track Face loads nothing");
    // These weights don't load: the analysis still finishes, following motion.
    let r = s.execute("reframe.analyze", json!({"layer": clip.0, "wait": true})).unwrap();
    assert_eq!(r["faceModel"], false, "{r}");
    assert_eq!(s.chosen_model(Task::Face), CLASSICAL);
    // A loaded Track Face model comes first.
    s.models.set_face(Some(Arc::new(Bright)));
    assert_eq!(s.reframe_face().id(), Some("bright"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// A Slide from Left on an Auto-Reframed clip starts just beyond the
/// frame's edge: the slide measures the 9:16 window Auto Reframe keeps, not the whole 16:9 layer
/// (from 376 px out of a 180 px frame the window showed nothing for the slide's first tenth and
/// was a third in at 15 %).
#[test]
fn a_slide_in_on_a_reframed_clip_starts_at_the_frame_edge() {
    let (mut s, a, _) = reframed_transition("push");
    s.execute("anim.applyInOut", json!({"layers": [a.0], "preset": "slide.left", "edge": "in", "duration": 1.0, "unlinked": true})).unwrap();
    let l = layer(&s, a);
    let first = l.props.prop("transform/position").unwrap().keys.first().map(|k| k.value.as_vec3()[0]).unwrap();
    // The window (90 px each side of the centre at 90) ends 2 px left of the frame.
    assert!((first - (90.0 - 182.0)).abs() < 0.5, "the slide starts at {first}");
    let (red, _) = red_blue(&s, Tick(l.in_point.0 + Tick::from_seconds_f64(0.15).0));
    assert!(red > 0.5, "15 % into the slide: red {red}");
}

/// A failed load of the installed face model is remembered only while
/// the file stays the same: a model reinstalled at the same path (Settings, under Classic) is
/// loaded again, not answered with the old file's failure until a restart.
#[test]
fn a_reinstalled_face_model_is_loaded_again() {
    use effectcraft_segment::FACE_LANDMARKER;
    let dir = std::env::temp_dir().join(format!("ec-reframe-reload-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(FACE_LANDMARKER.file_name);
    let write = |byte: u8, at: std::time::SystemTime| {
        std::fs::write(&path, vec![byte; FACE_LANDMARKER.size as usize]).unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(at).unwrap();
    };
    let t0 = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_700_000_000);
    write(0, t0);
    let s = Session { models_dir: Some(dir.clone()), ..Default::default() };
    let first = s.reframe_face().load().err().expect("these weights don't load");
    // Remembered: the same file isn't read again.
    assert_eq!(s.reframe_face().load().err().as_deref(), Some(first.as_str()));
    // Reinstalled (other bytes, a later time): loaded again (its own SHA-256 in the error).
    write(1, t0 + std::time::Duration::from_secs(60));
    let second = s.reframe_face().load().err().expect("these weights don't load either");
    assert_ne!(second, first, "the reinstalled file was loaded again");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_clip_added_to_a_version_gets_auto_reframe_in_one_undo_step() {
    struct VersionMedia;
    impl effectcraft_engine::Importer for VersionMedia {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            let (w, h) = if path.ends_with("_tall.mp4") { (180, 320) } else { (320, 180) };
            Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Video,
                width: w,
                height: h,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(5.0),
                has_video: true,
                has_audio: false,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let fill = 320.0 / 180.0 * 100.0;
    let reframed = |s: &Session, id: LayerId| layer(s, id).effects().is_some_and(|f| f.groups().any(|g| g.match_id == effectcraft_effects::autoreframe::ID));
    let scale_x = |s: &Session, id: LayerId| layer(s, id).props.prop("transform/scale").unwrap().value.components()[0];
    let mut s = Session { importer: Some(Arc::new(VersionMedia)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Edit", "width": 320, "height": 180, "frameRate": 30, "duration": 20})).unwrap();
    let wide = s.execute("file.import", json!({"paths": ["/m/a_wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 0})).unwrap();
    s.execute("sequence.makeVersion", json!({"aspect": "9:16", "analyze": false})).unwrap();
    let steps = s.history.undo.len();
    let r = s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 6, "analyze": false})).unwrap();
    let id = LayerId(r["layer"].as_u64().unwrap());
    assert!(reframed(&s, id), "{r}");
    assert_eq!(r["autoReframe"]["layer"], json!(id.0), "{r}");
    assert!((scale_x(&s, id) - fill).abs() < 0.1, "{}", scale_x(&s, id));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    s.execute("edit.undo", json!({})).unwrap();
    assert!(s.active_comp().unwrap().layer(id).is_none(), "undo takes the clip and its effect away");
    let r = s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 6})).unwrap();
    assert_eq!(r["autoReframe"]["analysis"]["started"], json!(true), "{r}");
    s.wait_jobs();
}

#[test]
fn edit_to_music_in_a_version_reframes_every_cut_and_analyses_them_after() {
    use effectcraft_cuts::beats::{BEAT_LABEL, comment};
    struct VersionMedia;
    impl effectcraft_engine::Importer for VersionMedia {
        fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
            let (w, h) = if path.ends_with("_tall.mp4") { (180, 320) } else { (320, 180) };
            Ok(Footage {
                path: path.to_string(),
                kind: FootageKind::Video,
                width: w,
                height: h,
                frame_rate: FrameRate::FPS_30,
                duration: Tick::from_seconds_f64(5.0),
                has_video: true,
                has_audio: false,
                loop_count: 1,
                ..Default::default()
            })
        }
    }
    let fill = 320.0 / 180.0 * 100.0;
    let reframed = |s: &Session, id: LayerId| layer(s, id).effects().is_some_and(|f| f.groups().any(|g| g.match_id == effectcraft_effects::autoreframe::ID));
    let scale_x = |s: &Session, id: LayerId| layer(s, id).props.prop("transform/scale").unwrap().value.components()[0];
    let mut s = Session { importer: Some(Arc::new(VersionMedia)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Edit", "width": 320, "height": 180, "frameRate": 30, "duration": 20})).unwrap();
    let wide = s.execute("file.import", json!({"paths": ["/m/a_wide.mp4"]})).unwrap()["items"][0].as_u64().unwrap();
    s.execute("clip.add", json!({"item": wide, "lane": 0, "time": 0})).unwrap();
    s.execute("sequence.makeVersion", json!({"aspect": "9:16", "analyze": false})).unwrap();
    let cid = s.active_comp_id().unwrap();
    s.edit("Beats", None, |p, _| {
        let c = p.comp_mut(cid).unwrap();
        for (k, at) in [6.0, 7.0, 8.0].into_iter().enumerate() {
            c.markers.push(effectcraft_project::Marker {
                time: Tick::from_seconds_f64(at),
                comment: comment(1, 1 + k as u32, false),
                label: BEAT_LABEL,
                ..Default::default()
            });
        }
        Ok(())
    })
    .unwrap();
    let steps = s.history.undo.len();
    let r = s.execute("edit.toMusic", json!({"items": [wide], "from": 6.0})).unwrap();
    let cuts: Vec<LayerId> = r["layers"].as_array().unwrap().iter().map(|v| LayerId(v.as_u64().unwrap())).collect();
    assert_eq!(cuts.len(), 2, "{r}");
    for id in &cuts {
        assert!(reframed(&s, *id), "cut {id:?} reframed");
        assert!((scale_x(&s, *id) - fill).abs() < 0.1, "{}", scale_x(&s, *id));
    }
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    s.wait_jobs();
    assert_eq!(s.job_log.iter().filter(|j| j.kind == "reframe").count(), cuts.len(), "{:?}", s.job_log);
}

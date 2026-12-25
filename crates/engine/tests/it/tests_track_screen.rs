//! The screen replacement helper: the automatic Motion Target, Re-track from Here,
//! Replace Screen and the quality strip's data.

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_engine::Session;
use effectcraft_engine::test_support::layer_mut;
use effectcraft_project::track_screen::{effective_target, lost_times, quality_keys};
use effectcraft_project::{Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, PropGroup, Value, build};
use effectcraft_raster::Image;
use effectcraft_render::FootageSource;
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

const W: u32 = 320;
const H: u32 = 240;
const FPS: u32 = 25;

fn texture(x: f64, y: f64) -> f32 {
    let v = (x * 0.31).sin() * 0.12 + (y * 0.23 + x * 0.07).sin() * 0.12 + ((x + 2.0 * y) * 0.113).sin() * 0.1 + (x * 0.9).sin() * (y * 0.77).cos() * 0.08;
    (0.5 + v) as f32
}

fn pose(f: u32) -> [f64; 2] {
    let t = f as f64;
    [150.0 + 2.37 * t, 110.0 + 1.13 * t]
}

/// A textured patch on a known path.
struct Synth;

impl FootageSource for Synth {
    fn frame(&self, _: ItemId, _: &Footage, t: Tick) -> Option<Arc<Image>> {
        let f = (t.seconds() * FPS as f64).round().max(0.0) as u32;
        let c = pose(f);
        let mut img = Image::new(W, H);
        for y in 0..H {
            for x in 0..W {
                let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                let (dx, dy) = (px - c[0], py - c[1]);
                let v = if dx.abs() <= 50.0 && dy.abs() <= 50.0 { texture(dx, dy) } else { 0.6 * texture(px * 0.7, py * 0.7) };
                img.set(x, y, [v, v, v, 1.0]);
            }
        }
        Some(Arc::new(img))
    }
}

fn frame_time(f: u32) -> Tick {
    FrameRate::new(FPS as i64, 1).tick_of(f as i64)
}

/// A comp with only the synthetic clip.
fn setup() -> (Session, LayerId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Track", "width": W, "height": H, "frameRate": FPS, "duration": 1})).unwrap();
    s.execute("sequence.convert", json!({"on": false})).unwrap(); // comp.new makes a sequence; new layers stack on top of a plain comp
    let cid = s.active_comp_id().unwrap();
    let clip = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: "synthetic.mov".into(),
                kind: FootageKind::Video,
                width: W,
                height: H,
                pixel_aspect: 1.0,
                frame_rate: FrameRate::new(FPS as i64, 1),
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                ..Default::default()
            };
            let item = p.add_item("clip", Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (W, H), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = Arc::new(Synth);
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    (s, clip)
}

/// A solid added directly above `below`.
fn new_solid(s: &mut Session, below: LayerId) -> LayerId {
    s.execute("layer.select", json!({"layers": [below.0]})).unwrap();
    LayerId(s.execute("layer.newSolid", json!({"width": 100, "height": 100, "color": "#ff0000"})).unwrap()["layer"].as_u64().unwrap())
}

fn points(s: &Session, layer: LayerId) -> Vec<PropGroup> {
    s.active_comp().unwrap().layer(layer).unwrap().trackers().next().unwrap().0.track_points().cloned().collect()
}

fn position_keys(s: &Session, layer: LayerId) -> usize {
    s.active_comp().unwrap().layer(layer).unwrap().props.prop("transform/position").unwrap().keys.len()
}

fn track_the_patch(s: &mut Session) {
    s.execute("track.setPoint", json!({"point": 1, "center": pose(0), "featureSize": [36, 36], "searchSize": [80, 80]})).unwrap();
    s.execute("time.set", json!({"time": 0})).unwrap();
    s.execute("track.analyze", json!({"wait": true})).unwrap();
    s.poll_track();
}

/// Applies `f` to every track point of the clip's first tracker.
fn edit_points(s: &mut Session, clip: LayerId, f: impl Fn(usize, &mut PropGroup)) {
    let cid = s.active_comp_id().unwrap();
    s.edit("edit points", None, |p, _| {
        let l = layer_mut(p, cid, clip)?;
        let uid = l.trackers().next().map(|(g, _)| g.uid).unwrap();
        let g = l.props.find_group_mut(uid).unwrap();
        let mut i = 0;
        for c in &mut g.children {
            if let effectcraft_project::Node::Group(tp) = c {
                f(i, tp);
                i += 1;
            }
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn the_motion_target_follows_a_layer_added_after_track_new() {
    let (mut s, clip) = setup();
    s.execute("track.new", json!({"kind": "transform"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let eff = |s: &Session| {
        let c = s.project.comp(cid).unwrap();
        let l = c.layer(clip).unwrap();
        effective_target(c, l, l.trackers().next().unwrap().0.uid)
    };
    assert_eq!(eff(&s), None, "nothing above the clip yet");
    track_the_patch(&mut s);
    assert!(s.execute("track.apply", json!({})).is_err(), "no target yet");
    let solid = new_solid(&mut s, clip);
    assert_eq!(eff(&s), Some(solid));
    let st = s.execute("track.status", json!({})).unwrap();
    assert_eq!((st["tracker"]["autoTarget"].as_bool(), st["tracker"]["effectiveTarget"].as_u64()), (Some(true), Some(solid.0)), "{st}");
    s.execute("track.apply", json!({})).unwrap();
    assert_eq!(position_keys(&s, solid), 25, "Apply targets the layer added later");
}

#[test]
fn edit_target_ends_the_automatic_target_and_auto_restores_it() {
    let (mut s, clip) = setup();
    let first = new_solid(&mut s, clip);
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    s.execute("track.new", json!({"kind": "transform"})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let uid = s.project.comp(cid).unwrap().layer(clip).unwrap().trackers().next().unwrap().0.uid;
    let eff = |s: &Session| {
        let c = s.project.comp(cid).unwrap();
        effective_target(c, c.layer(clip).unwrap(), uid)
    };
    assert_eq!(eff(&s), Some(first));
    // Picking the layer that is the target already keeps it automatic.
    s.execute("track.setTarget", json!({"target": first.0})).unwrap();
    let second = new_solid(&mut s, clip);
    assert_eq!(eff(&s), Some(second));
    // Another layer: explicit, no longer following.
    s.execute("track.setTarget", json!({"target": first.0})).unwrap();
    let third = new_solid(&mut s, clip);
    assert_eq!(eff(&s), Some(first), "an explicit target stays");
    s.execute("track.setTarget", json!({"target": "auto"})).unwrap();
    assert_eq!(eff(&s), Some(third));
    // The flag is saved with the project and undone with the edit.
    let back = effectcraft_project::Project::from_json(&s.project.to_json()).unwrap();
    assert!(back.comp(cid).unwrap().layer(clip).unwrap().auto_target_of(uid));
    assert!(s.undo());
    assert_eq!(eff(&s), Some(first));
}

#[test]
fn retrack_from_here_changes_the_points_after_the_playhead_only() {
    let (mut s, clip) = setup();
    s.execute("track.new", json!({"kind": "transform"})).unwrap();
    track_the_patch(&mut s);
    let before = points(&s, clip)[0].get("featureCenter").unwrap().clone();
    assert_eq!(before.keys.len(), 25);
    // Knock the whole track 50 px off.
    edit_points(&mut s, clip, |_, tp| {
        for k in &mut tp.get_mut("featureCenter").unwrap().keys {
            let v = k.value.as_vec2();
            k.value = Value::Vec2([v[0] + 50.0, v[1]]);
        }
    });
    s.execute("time.set", json!({"time": frame_time(10).seconds()})).unwrap();
    // Re-place the point on the patch at frame 10 and track on from there.
    s.execute("track.retrackFromHere", json!({"point": 1, "center": pose(10), "wait": true})).unwrap();
    s.poll_track();
    let fc = points(&s, clip)[0].get("featureCenter").unwrap().clone();
    let dist = |a: [f64; 2], b: [f64; 2]| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
    for f in 0..10 {
        let was = before.value_at(frame_time(f)).as_vec2();
        assert!(dist(fc.value_at(frame_time(f)).as_vec2(), [was[0] + 50.0, was[1]]) < 1e-6, "frame {f} (before the playhead) kept");
    }
    for f in 10..25 {
        assert!(dist(fc.value_at(frame_time(f)).as_vec2(), pose(f)) < 0.5, "frame {f} re-tracked: {:?}", fc.value_at(frame_time(f)));
    }
}

/// Four track points on a square, keyed at two times (the second shifted right by `shift` px).
fn fake_perspective_track(s: &mut Session, clip: LayerId, shift: f64) {
    let corners = [[90.0, 70.0], [230.0, 70.0], [90.0, 170.0], [230.0, 170.0]];
    edit_points(s, clip, |i, tp| {
        for (f, d) in [(0u32, 0.0), (5, shift)] {
            let v = Value::Vec2([corners[i][0] + d, corners[i][1]]);
            for m in ["featureCenter", "attachPoint"] {
                effectcraft_keyframe::set_key(&mut tp.get_mut(m).unwrap().keys, effectcraft_keyframe::Keyframe::new(frame_time(f), v.clone()));
            }
            effectcraft_keyframe::set_key(
                &mut tp.get_mut("confidence").unwrap().keys,
                effectcraft_keyframe::Keyframe::new(frame_time(f), Value::Scalar(100.0)),
            );
        }
    });
}

fn corner_pin_keys(s: &Session, layer: LayerId) -> Option<usize> {
    let l = s.active_comp().unwrap().layer(layer).unwrap();
    l.props.sub("effects")?.groups().find(|g| g.match_id == "ec.distort.cornerpin").map(|g| g.get("ul").unwrap().keys.len())
}

#[test]
fn replace_screen_corner_pins_the_layer_above_in_one_undo_step() {
    let (mut s, clip) = setup();
    let screen = new_solid(&mut s, clip);
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    s.execute("track.new", json!({"kind": "perspective"})).unwrap();
    assert!(s.execute("track.replaceScreen", json!({})).is_err(), "nothing analysed yet");
    fake_perspective_track(&mut s, clip, 12.0);
    let r = s.execute("track.replaceScreen", json!({})).unwrap();
    assert_eq!(r["replacement"], json!(screen.0));
    assert_eq!(corner_pin_keys(&s, screen), Some(2), "the Corner Pin keys land on the replacement");
    assert_eq!(corner_pin_keys(&s, clip), None);
    assert!(s.undo());
    assert_eq!(corner_pin_keys(&s, screen), None, "one undo step");
    // An explicit replacement gets the pin and becomes the target.
    let other = new_solid(&mut s, screen);
    s.execute("track.replaceScreen", json!({"replacement": screen.0})).unwrap();
    assert_eq!(corner_pin_keys(&s, screen), Some(2));
    assert_eq!(corner_pin_keys(&s, other), None);
    let st = s.execute("track.status", json!({})).unwrap();
    assert_eq!((st["tracker"]["autoTarget"].as_bool(), st["tracker"]["effectiveTarget"].as_u64()), (Some(false), Some(screen.0)), "{st}");
}

#[test]
fn replace_screen_needs_a_corner_pin_track() {
    let (mut s, clip) = setup();
    new_solid(&mut s, clip);
    s.execute("track.new", json!({"kind": "transform"})).unwrap();
    let e = s.execute("track.replaceScreen", json!({})).unwrap_err().to_string();
    assert!(e.contains("Perspective"), "{e}");
}

#[test]
fn the_quality_strip_marks_the_low_confidence_span() {
    let (mut s, clip) = setup();
    s.execute("track.new", json!({"kind": "transform"})).unwrap();
    track_the_patch(&mut s);
    edit_points(&mut s, clip, |_, tp| {
        for k in &mut tp.get_mut("confidence").unwrap().keys {
            if (frame_time(8)..=frame_time(11)).contains(&k.time) {
                k.value = Value::Scalar(20.0);
            }
        }
    });
    let l = s.active_comp().unwrap().layer(clip).unwrap();
    let (g, st) = l.trackers().next().unwrap();
    assert_eq!(quality_keys(g).len(), 25);
    assert_eq!(lost_times(g, st.options.threshold), (8..=11).map(frame_time).collect::<Vec<_>>());
}

/// Replace Screen again after a re-track re-pins the Corner Pin that is
/// there (Apply alone stacks a second one, which distorts the replacement twice).
#[test]
fn replace_screen_again_repins_instead_of_stacking_a_second_corner_pin() {
    let (mut s, clip) = setup();
    let screen = new_solid(&mut s, clip);
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    s.execute("track.new", json!({"kind": "perspective"})).unwrap();
    fake_perspective_track(&mut s, clip, 12.0);
    s.execute("track.replaceScreen", json!({})).unwrap();
    let ul_at_5 = |s: &Session| -> Vec<[f64; 2]> {
        let l = s.active_comp().unwrap().layer(screen).unwrap();
        l.props
            .sub("effects")
            .unwrap()
            .groups()
            .filter(|g| g.match_id == "ec.distort.cornerpin")
            .map(|g| g.get("ul").unwrap().value_at(frame_time(5)).as_vec2())
            .collect()
    };
    let first = ul_at_5(&s);
    assert_eq!(first.len(), 1);
    // The track moves (a re-track), and the screen is replaced again.
    fake_perspective_track(&mut s, clip, 40.0);
    s.execute("track.replaceScreen", json!({})).unwrap();
    let again = ul_at_5(&s);
    assert_eq!(again.len(), 1, "one Corner Pin, not two stacked");
    assert!((again[0][0] - first[0][0] - 28.0).abs() < 1e-6, "the pin follows the new track: {first:?} -> {again:?}");
    assert_eq!(corner_pin_keys(&s, screen), Some(2));
    assert!(s.undo());
    assert_eq!(ul_at_5(&s), first, "the re-pin is one undo step");
}

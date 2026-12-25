//! Engine fixes that need a `Session`.

use effectcraft_keyframe::Value as KV;
use effectcraft_project::LayerId;
use serde_json::json;

use effectcraft_engine::Session;

/// The "Title" button: a readable default (about 120 px at 1080p, a dark stroke), and
/// the caller's own size still wins.
#[test]
fn a_new_title_is_readable_by_default() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 60, "width": 1920, "height": 1080})).unwrap();
    let doc_of = |s: &mut Session, p: serde_json::Value| {
        let id = s.execute("clip.addTitle", p).unwrap()["layer"].as_u64().unwrap();
        let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
        let KV::Text(d) = &l.props.prop("text/sourceText").unwrap().value else { panic!("text") };
        d.as_ref().clone()
    };
    let d = doc_of(&mut s, json!({"time": 0.0}));
    assert_eq!(d.size, 120.0);
    assert!(d.apply_stroke && d.stroke_width >= 3.0 && d.stroke[3] > 0.99 && d.stroke[0] < 0.1, "{d:?}");
    let d = doc_of(&mut s, json!({"time": 10.0, "size": 40.0}));
    assert_eq!(d.size, 40.0, "an explicit size wins");
}

/// Layer > New > Adjustment Layer in a sequence spans its clips, so Trim Sequence to Content
/// still trims to them.
#[test]
fn an_adjustment_layer_in_a_sequence_spans_the_content() {
    use effectcraft_time::Tick;
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "frameRate": 30, "duration": 60})).unwrap();
    s.execute("clip.addTitle", json!({"time": 0.0, "duration": 5.0})).unwrap();
    let id = s.execute("layer.newAdjustment", json!({})).unwrap()["layer"].as_u64().unwrap();
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
    assert_eq!(l.out_point, Tick::from_seconds_f64(5.0));
    let r = s.execute("sequence.trimToContent", json!({})).unwrap();
    assert_eq!(r["duration"].as_f64(), Some(5.0));
    // A gap at the start: it starts with the first clip, not at 0.
    s.execute("project.setup", json!({"name": "Gap", "frameRate": 30, "duration": 60})).unwrap();
    s.execute("clip.addTitle", json!({"time": 10.0, "duration": 5.0})).unwrap();
    let id = s.execute("layer.newAdjustment", json!({})).unwrap()["layer"].as_u64().unwrap();
    let l = s.active_comp().unwrap().layer(LayerId(id)).unwrap().clone();
    assert_eq!((l.in_point, l.out_point), (Tick::from_seconds_f64(10.0), Tick::from_seconds_f64(15.0)));
    // An empty sequence has no clips to span: the sequence-long layer, as before.
    s.execute("project.setup", json!({"name": "Empty", "frameRate": 30, "duration": 60})).unwrap();
    let id = s.execute("layer.newAdjustment", json!({})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(s.active_comp().unwrap().layer(LayerId(id)).unwrap().out_point, Tick::from_seconds_f64(60.0));
    // A plain composition keeps the comp-long layer.
    s.execute("project.setup", json!({"kind": "comp", "name": "Plain", "frameRate": 30, "duration": 20})).unwrap();
    let id = s.execute("layer.newAdjustment", json!({})).unwrap()["layer"].as_u64().unwrap();
    assert_eq!(s.active_comp().unwrap().layer(LayerId(id)).unwrap().out_point, Tick::from_seconds_f64(20.0));
}

/// A 160 × 120, 25 fps clip: one still texture to frame 14, a new random one every frame from 15
/// (the tracker loses its feature there).
struct LosesTheFeature;

impl effectcraft_render::FootageSource for LosesTheFeature {
    fn frame(
        &self,
        _: effectcraft_project::ItemId,
        ft: &effectcraft_project::Footage,
        t: effectcraft_time::Tick,
    ) -> Option<std::sync::Arc<effectcraft_raster::Image>> {
        let f = ft.frame_rate.frame_at(t);
        let seed = if f < 15 { 1 } else { 1000 + f as u32 };
        let mut img = effectcraft_raster::Image::new(ft.width, ft.height);
        for (i, p) in img.data.iter_mut().enumerate() {
            let mut h = (i as u32).wrapping_mul(2654435761) ^ seed.wrapping_mul(40503);
            h ^= h >> 15;
            h = h.wrapping_mul(2246822519);
            h ^= h >> 13;
            let v = (h % 1000) as f32 / 1000.0;
            *p = [v, v, v, 1.0];
        }
        Some(std::sync::Arc::new(img))
    }
}

/// The Track Motion toast names the comp frame where confidence first fell
/// (the track starts at frame 10 here), not how many steps into the analysis it was.
#[test]
fn the_track_toast_names_the_comp_frame_of_the_first_unsure_frame() {
    use effectcraft_project::{Footage, FootageKind, ItemKind, LayerSource, build};
    use effectcraft_time::{FrameRate, Tick};
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Track", "width": 160, "height": 120, "frameRate": 25, "duration": 1})).unwrap();
    let cid = s.active_comp_id().unwrap();
    let clip = s
        .edit("clip", None, |p, _| {
            let footage = Footage {
                path: "track.mov".into(),
                kind: FootageKind::Video,
                width: 160,
                height: 120,
                frame_rate: FrameRate::new(25, 1),
                duration: Tick::from_seconds_f64(1.0),
                has_video: true,
                loop_count: 1,
                codec: "SYN".into(),
                ..Default::default()
            };
            let item = p.add_item("clip", effectcraft_color::Label::Aqua, None, ItemKind::Footage(footage));
            let comp = p.comp(cid).unwrap().clone();
            let l = build::layer(p, &comp, "Clip", LayerSource::Footage { item }, (160, 120), None);
            let id = l.id;
            p.comp_mut(cid).unwrap().layers.insert(0, l);
            Ok(id)
        })
        .unwrap();
    s.footage = std::sync::Arc::new(LosesTheFeature);
    s.execute("layer.select", json!({"layers": [clip.0]})).unwrap();
    s.execute("track.motion", json!({})).unwrap();
    s.execute("time.set", json!({"time": 10.0 / 25.0})).unwrap();
    s.execute("track.setPoint", json!({"point": 1, "center": [80.0, 60.0], "featureSize": [24, 24], "searchSize": [48, 48]})).unwrap();
    s.execute("track.options", json!({"threshold": 80, "action": "continue"})).unwrap();
    s.events.clear();
    s.execute("track.analyze", json!({"direction": "forward", "wait": true})).unwrap();
    s.poll_track();
    let msg = s
        .events
        .iter()
        .find_map(|e| match e {
            effectcraft_engine::Event::Toast { message, .. } if message.starts_with("Tracked") => Some(message.clone()),
            _ => None,
        })
        .expect("a Track Motion toast");
    assert!(msg.contains("below 80 % confidence (from frame 15)"), "{msg}");
}

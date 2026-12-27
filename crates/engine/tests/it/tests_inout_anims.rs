//! Hollistic (In / Out animations): `anim.applyInOut` / `anim.inOutPresets` — CapCut-style In and
//! Out presets anchored to a clip's own edges, relative to its own look.

use std::sync::Arc;

use effectcraft_keyframe::{Keyframe, Value as KV};
use effectcraft_project::edit_sequence;
use effectcraft_project::{Footage, FootageKind, Layer, LayerId};
use effectcraft_time::{FrameRate, Tick};
use serde_json::{Value, json};

use effectcraft_engine::Session;

/// `*.png`: a 640×360 still.
struct Media;
impl effectcraft_engine::Importer for Media {
    fn probe(&self, path: &str) -> std::result::Result<Footage, String> {
        Ok(Footage {
            path: path.to_string(),
            kind: FootageKind::Still,
            width: 640,
            height: 360,
            frame_rate: FrameRate::FPS_30,
            duration: Tick::ZERO,
            has_video: true,
            has_audio: false,
            loop_count: 1,
            ..Default::default()
        })
    }
}

const PATHS: [&str; 4] = ["transform/position", "transform/scale", "transform/rotation", "transform/opacity"];

fn t(s: f64) -> Tick {
    Tick::from_seconds_f64(s)
}

/// A 1280×720 sequence with a still clip on V1 at 2-8 s and the playhead at 5 s.
fn session() -> (Session, LayerId) {
    let mut s = Session { importer: Some(Arc::new(Media)), ..Default::default() };
    s.execute("project.setup", json!({"name": "Master", "width": 1280, "height": 720, "frameRate": 30, "duration": 30})).unwrap();
    let item = s.execute("file.import", json!({"paths": ["/m/photo.png"]})).unwrap()["items"][0].as_u64().unwrap();
    let id = LayerId(s.execute("clip.add", json!({"item": item, "lane": 0, "time": 2.0, "out": 6.0})).unwrap()["layer"].as_u64().unwrap());
    s.execute("time.set", json!({"time": 5.0})).unwrap();
    s.state.selected_layers = vec![id];
    let l = layer(&s, id);
    assert_eq!((l.in_point, l.out_point), (t(2.0), t(8.0)));
    (s, id)
}

fn layer(s: &Session, id: LayerId) -> Layer {
    s.active_comp().unwrap().layer(id).unwrap().clone()
}

/// Property `path` of clip `id` at comp time `at`.
fn val(s: &Session, id: LayerId, path: &str, at: Tick) -> Vec<f64> {
    let l = layer(s, id);
    l.props.prop(path).unwrap().value_at(l.layer_time(at)).components()
}

fn keys(s: &Session, id: LayerId, path: &str) -> Vec<Keyframe> {
    layer(s, id).props.prop(path).unwrap().keys.clone()
}

fn effects(s: &Session, id: LayerId) -> Vec<String> {
    layer(s, id).props.sub("effects").map(|fx| fx.groups().map(|g| g.match_id.clone()).collect()).unwrap_or_default()
}

fn close(a: &[f64], b: &[f64], eps: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= eps)
}

fn apply(s: &mut Session, id: LayerId, preset: &str, edge: &str, p: Value) -> Value {
    let mut q = json!({"layers": [id.0], "preset": preset, "edge": edge});
    if let (Some(o), Some(extra)) = (q.as_object_mut(), p.as_object()) {
        o.extend(extra.clone());
    }
    s.execute("anim.applyInOut", q).unwrap_or_else(|e| panic!("{preset} {edge}: {e}"))
}

#[test]
fn the_listing_has_every_preset_on_both_edges() {
    let (mut s, _) = session();
    let all = s.execute("anim.inOutPresets", json!({})).unwrap();
    let all = all.as_array().unwrap();
    let n = edit_sequence::anim::PRESETS.len();
    assert_eq!(all.len(), 2 * n);
    let ins = s.execute("anim.inOutPresets", json!({"edge": "in"})).unwrap();
    assert_eq!(ins.as_array().unwrap().len(), n);
    for p in all {
        for k in ["id", "edge", "name", "description", "defaultDuration", "moves"] {
            assert!(!p[k].is_null(), "{p}: {k}");
        }
    }
    let ids: Vec<&str> = ins.as_array().unwrap().iter().map(|p| p["id"].as_str().unwrap()).collect();
    for want in [
        "none",
        "fade",
        "slideFade.left",
        "slideFade.bottom",
        "slide.right",
        "zoomIn",
        "zoomOut",
        "pop",
        "rise",
        "drop",
        "spin",
        "blur",
        "wipe.left",
        "wipe.bottom",
    ] {
        assert!(ids.contains(&want), "{want}");
    }
    assert!(s.execute("anim.inOutPresets", json!({"edge": "sideways"})).is_err());
}

#[test]
fn every_preset_keys_the_clip_edge_and_rests_on_its_own_look() {
    let d = 0.6;
    for pr in edit_sequence::anim::PRESETS.iter().filter(|p| p.id != "none") {
        for edge in ["in", "out"] {
            let (mut s, id) = session();
            let before = layer(&s, id);
            let n = s.history.undo.len();
            let r = apply(&mut s, id, pr.id, edge, json!({"duration": d}));
            assert_eq!(s.history.undo.len(), n + 1, "{} {edge}: one undo step", pr.id);
            assert!((r["clips"][0]["duration"].as_f64().unwrap() - d).abs() < 1e-9, "{r}");
            let (anchor, rest) = if edge == "in" { (2.0, 2.0 + d) } else { (8.0, 8.0 - d) };
            // Untouched outside the animation, and exactly the clip's own value at its far end.
            let outside: Vec<f64> = if edge == "in" { vec![rest, rest + 0.05, 4.0, 5.0, 7.99] } else { vec![2.0, 4.0, 5.0, rest - 0.05, rest] };
            for path in PATHS {
                let own = before.props.prop(path).unwrap().value.components();
                for at in &outside {
                    assert!(close(&val(&s, id, path, t(*at)), &own, 1e-9), "{} {edge}: {path} at {at}: {:?} vs {own:?}", pr.id, val(&s, id, path, t(*at)));
                }
                // Keys only at the clip's edge and the animation's end: never at the playhead.
                for k in keys(&s, id, path) {
                    let at = layer(&s, id).comp_time(k.time);
                    assert!(at == t(anchor) || at == t(rest), "{} {edge}: {path} key at {}", pr.id, at.seconds());
                }
            }
            // Something changes at the edge.
            let moved = PATHS.iter().any(|p| !close(&val(&s, id, p, t(anchor)), &before.props.prop(p).unwrap().value.components(), 1e-6));
            let fx = effects(&s, id);
            assert_eq!(fx.len(), usize::from(pr.effect.is_some()), "{} {edge}: {fx:?}", pr.id);
            assert!(moved || !fx.is_empty(), "{} {edge}: nothing animates", pr.id);
            if let Some(e) = pr.effect {
                assert_eq!(fx, [e.to_string()]);
                let g = layer(&s, id).props.sub("effects").unwrap().groups().next().unwrap().clone();
                let param = if e == edit_sequence::LINEAR_WIPE { "completion" } else { "blurriness" };
                let l = layer(&s, id);
                let at = |x: f64| g.prop(param).unwrap().value_at(l.layer_time(t(x))).components()[0];
                assert!(at(anchor) > 1.0 && at(rest).abs() < 1e-9 && at(5.0).abs() < 1e-9, "{} {edge}: {} {} {}", pr.id, at(anchor), at(rest), at(5.0));
            }
            // A full slide starts off the frame.
            if pr.id.starts_with("slide.") {
                let p = val(&s, id, "transform/position", t(anchor));
                assert!(p[0] <= -320.0 || p[0] >= 1280.0 + 320.0 || p[1] <= -180.0 || p[1] >= 720.0 + 180.0, "{}: {p:?}", pr.id);
            }
            s.execute("edit.undo", json!({})).unwrap();
            assert_eq!(layer(&s, id).props, before.props, "{} {edge}: undone", pr.id);
            assert_eq!(layer(&s, id).clip, before.clip);
        }
    }
}

#[test]
fn a_scale_ramp_under_the_animations_keeps_playing() {
    for eased in [false, true] {
        let (mut s, id) = session();
        // A slow push-in across the whole clip, keyed at its in and out points.
        s.edit("push-in", None, |p, _| {
            let cid = p.items.keys().copied().find(|i| p.comp(*i).is_some_and(|c| c.layer(id).is_some())).unwrap();
            let l = p.comp_mut(cid).unwrap().layer_mut(id).unwrap();
            let (a, b) = (l.layer_time(t(2.0)), l.layer_time(t(8.0)));
            let k = |at, v: f64| {
                let k = Keyframe::new(at, KV::Vec3([v, v, 100.0]));
                if eased { k.eased() } else { k }
            };
            l.props.prop_mut("transform/scale").unwrap().keys = vec![k(a, 100.0), k(b, 130.0)];
            Ok(())
        })
        .unwrap();
        let ramp = keys(&s, id, "transform/scale");
        let before: Vec<Vec<f64>> = (0..=60).map(|i| val(&s, id, "transform/scale", t(2.0 + i as f64 * 0.1))).collect();
        apply(&mut s, id, "zoomIn", "in", json!({"duration": 0.6}));
        apply(&mut s, id, "zoomOut", "out", json!({"duration": 0.6}));
        for (i, b) in before.iter().enumerate() {
            let at = 2.0 + i as f64 * 0.1;
            let now = val(&s, id, "transform/scale", t(at));
            if (2.6..=7.4).contains(&at) {
                assert!(close(&now, b, 1e-6), "eased {eased} at {at}: {now:?} vs {b:?}");
            }
        }
        // The edges: the clip's own scale there, changed by the preset.
        assert!(close(&val(&s, id, "transform/scale", t(2.0))[..2], &[85.0, 85.0], 1e-6), "{:?}", val(&s, id, "transform/scale", t(2.0)));
        assert!(close(&val(&s, id, "transform/scale", t(8.0))[..2], &[130.0 * 0.85, 130.0 * 0.85], 1e-6));
        // Re-applied and removed: the user's own keys come back as they were.
        apply(&mut s, id, "pop", "in", json!({}));
        apply(&mut s, id, "none", "in", json!({}));
        apply(&mut s, id, "none", "out", json!({}));
        assert_eq!(keys(&s, id, "transform/scale"), ramp, "eased {eased}");
        let c = layer(&s, id).clip.unwrap();
        assert!(c.baked.is_empty() && c.anim_in.is_none() && c.anim_out.is_none());
    }
}

#[test]
fn re_applying_replaces_and_none_removes() {
    let (mut s, id) = session();
    let before = layer(&s, id).props.clone();
    apply(&mut s, id, "blur", "in", json!({}));
    apply(&mut s, id, "slideFade.left", "in", json!({}));
    assert!(effects(&s, id).is_empty(), "the blur went with Blur In");
    assert_eq!(keys(&s, id, "transform/position").len(), 2);
    assert_eq!(keys(&s, id, "transform/opacity").len(), 2);
    apply(&mut s, id, "fade", "in", json!({}));
    assert!(keys(&s, id, "transform/position").is_empty(), "the slide went");
    assert_eq!(keys(&s, id, "transform/opacity").len(), 2);
    apply(&mut s, id, "wipe.bottom", "out", json!({"duration": 3.0, "feather": 10.0}));
    let c = layer(&s, id).clip.unwrap();
    assert_eq!(c.anim_in.as_ref().map(|a| a.preset.as_str()), Some("fade"));
    assert_eq!(c.anim_out.as_ref().map(|a| (a.preset.as_str(), a.len, a.feather)), Some(("wipe.bottom", t(3.0), Some(10.0))));
    assert_eq!(effects(&s, id), [edit_sequence::LINEAR_WIPE.to_string()]);
    let info = s.execute("sequence.info", json!({"layers": [id.0]})).unwrap();
    let clip = info["clips"].as_array().unwrap().iter().find(|c| c["layer"] == json!(id.0)).unwrap().clone();
    assert_eq!(clip["animIn"]["preset"], "fade");
    assert_eq!(clip["animOut"]["duration"], 3.0);
    apply(&mut s, id, "none", "in", json!({}));
    apply(&mut s, id, "none", "out", json!({}));
    assert_eq!(layer(&s, id).props, before, "nothing left");
    // Bad requests are refused and change nothing.
    for p in [
        json!({"preset": "sparkle", "edge": "in"}),
        json!({"preset": "fade", "edge": "middle"}),
        json!({"preset": "fade", "edge": "in", "duration": -1}),
        json!({"edge": "in"}),
    ] {
        let mut q = p.clone();
        q["layers"] = json!([id.0]);
        assert!(s.execute("anim.applyInOut", q).is_err(), "{p}");
    }
}

#[test]
fn in_and_out_share_a_short_clip_and_follow_a_split() {
    let (mut s, id) = session();
    apply(&mut s, id, "fade", "in", json!({"duration": 4.0}));
    let r = apply(&mut s, id, "fade", "out", json!({"duration": 4.0}));
    assert!((r["clips"][0]["duration"].as_f64().unwrap() - 2.0).abs() < 1e-9, "what the In leaves: {r}");
    let op = |s: &Session, id, at| val(s, id, "transform/opacity", t(at))[0];
    assert!(op(&s, id, 2.0).abs() < 1e-9 && (op(&s, id, 6.0) - 100.0).abs() < 1e-9 && op(&s, id, 8.0).abs() < 1e-9);
    // Split: the head keeps the In, the tail the Out.
    s.execute("clip.split", json!({"layers": [id.0], "time": 5.0})).unwrap();
    let c = s.active_comp().unwrap();
    let tail = c.layers.iter().find(|l| l.id != id && l.clip.is_some() && l.in_point == t(5.0)).unwrap().id;
    let (h, tl) = (layer(&s, id).clip.unwrap(), layer(&s, tail).clip.unwrap());
    assert!(h.anim_in.is_some() && h.anim_out.is_none() && tl.anim_in.is_none() && tl.anim_out.is_some());
    assert!((op(&s, tail, 5.0) - 100.0).abs() < 1e-9, "the tail starts at full: {}", op(&s, tail, 5.0));
    // The head's In now spans all of it (4 s asked, 3 s left), so it is all but in at its end.
    assert!(op(&s, id, 4.99) > 99.0, "the head ends at full: {}", op(&s, id, 4.99));
}

#[test]
fn a_fade_in_renders_from_nothing_at_the_in_point() {
    let mut s = Session::default();
    s.execute("project.setup", json!({"name": "Master", "width": 64, "height": 36, "frameRate": 30, "duration": 30})).unwrap();
    let id = LayerId(
        s.execute("clip.addLayer", json!({"kind": "solid", "color": "#ff0000", "lane": 0, "time": 1.0, "duration": 4.0})).unwrap()["layer"].as_u64().unwrap(),
    );
    s.execute("anim.applyInOut", json!({"layers": [id.0], "preset": "slideFade.left", "edge": "in"})).unwrap();
    let red = |s: &Session, at: f64| {
        let img = s.render(s.active_comp_id().unwrap(), t(at), effectcraft_render::RenderOpts::default());
        img.get(i64::from(img.width / 2), i64::from(img.height / 2))[0]
    };
    assert!(red(&s, 1.0) < 0.05, "transparent at the in point: {}", red(&s, 1.0));
    assert!(red(&s, 3.0) > 0.95, "opaque after it");
}

#[test]
fn titles_and_adjustment_clips_animate_too() {
    let (mut s, _) = session();
    let r = s.execute("clip.addTitle", json!({"time": 10.0, "duration": 4.0, "text": "Taipei"})).unwrap();
    let title = LayerId(r["layer"].as_u64().unwrap());
    let parts: Vec<u64> = r["layers"].as_array().map(|a| a.iter().filter_map(Value::as_u64).collect()).unwrap_or_else(|| vec![title.0]);
    let pos = val(&s, title, "transform/position", t(12.0));
    let pos10 = val(&s, title, "transform/position", t(10.0));
    apply(&mut s, title, "rise", "in", json!({}));
    for p in &parts {
        assert!(layer(&s, LayerId(*p)).clip.unwrap().anim_in.is_some(), "every linked part of the title");
    }
    let at_in = val(&s, title, "transform/position", t(10.0));
    assert!((at_in[1] - (pos10[1] + 0.05 * 720.0)).abs() < 1e-6 && (at_in[0] - pos10[0]).abs() < 1e-9, "{at_in:?} {pos10:?}");
    assert!(close(&val(&s, title, "transform/position", t(12.0)), &pos, 1e-9));
    assert!(val(&s, title, "transform/opacity", t(10.0))[0].abs() < 1e-9);
    let adj = LayerId(s.execute("clip.addAdjustment", json!({"time": 15.0, "duration": 3.0})).unwrap()["layer"].as_u64().unwrap());
    apply(&mut s, adj, "fade", "out", json!({}));
    assert!(val(&s, adj, "transform/opacity", t(18.0))[0].abs() < 1e-9);
    assert!((val(&s, adj, "transform/opacity", t(16.0))[0] - 100.0).abs() < 1e-9);
}

/// Trims keep the animations on the clip's new edges (the keys follow the
/// in and out points, nothing is left at the old ones).
#[test]
fn trims_keep_the_animations_on_the_new_edges() {
    let (mut s, id) = session();
    let pos = val(&s, id, "transform/position", t(5.0));
    apply(&mut s, id, "slideFade.left", "in", json!({}));
    apply(&mut s, id, "fade", "out", json!({}));
    s.execute("clip.trim", json!({"layers": [id.0], "edge": "in", "delta": 1.0})).unwrap();
    s.execute("clip.trim", json!({"layers": [id.0], "edge": "out", "delta": -1.0})).unwrap();
    let l = layer(&s, id);
    assert_eq!((l.in_point, l.out_point), (t(3.0), t(7.0)));
    let op = |s: &Session, at| val(s, id, "transform/opacity", t(at))[0];
    assert!(op(&s, 3.0).abs() < 1e-9 && op(&s, 7.0).abs() < 1e-9, "{} {}", op(&s, 3.0), op(&s, 7.0));
    assert!((op(&s, 5.0) - 100.0).abs() < 1e-9);
    let at_in = val(&s, id, "transform/position", t(3.0));
    assert!((at_in[0] - (pos[0] - 0.06 * 1280.0)).abs() < 1e-6 && (at_in[1] - pos[1]).abs() < 1e-9, "{at_in:?} {pos:?}");
    assert!(close(&val(&s, id, "transform/position", t(3.6)), &pos, 1e-9));
    // Two keys per edge, none left at the old in / out points.
    assert_eq!(keys(&s, id, "transform/position").len(), 2);
    let times: Vec<Tick> = keys(&s, id, "transform/opacity").iter().map(|k| k.time).collect();
    let lt = |at| l.layer_time(t(at));
    assert_eq!(times, vec![lt(3.0), lt(3.6), lt(6.4), lt(7.0)]);
}

/// Setting a property its In animation moves sets where the clip rests; no key is added, and the
/// animation follows.
#[test]
fn setting_a_property_under_an_animation_moves_the_clip_not_a_key() {
    let (mut s, id) = session();
    let own = val(&s, id, "transform/position", t(5.0));
    apply(&mut s, id, "slideFade.left", "in", json!({"duration": 0.5}));
    let (n, off) = (keys(&s, id, "transform/position").len(), val(&s, id, "transform/position", t(2.0))[0] - own[0]);
    assert!(off < -10.0);
    let rest = |s: &Session| val(s, id, "transform/position", t(5.0))[0];
    let set = |s: &mut Session, at: f64, x: f64| {
        s.execute("time.set", json!({"time": at})).unwrap();
        s.execute("prop.set", json!({"layer": id.0, "path": "transform/position", "value": [x, own[1]]})).unwrap();
    };
    // After the animation, and with the playhead before the clip: where it rests.
    for (at, x) in [(5.0, 300.0), (0.0, 420.0)] {
        set(&mut s, at, x);
        assert!((rest(&s) - x).abs() < 1e-6, "at {at}: {}", rest(&s));
        assert_eq!(keys(&s, id, "transform/position").len(), n);
        assert!((val(&s, id, "transform/position", t(2.0))[0] - x - off).abs() < 1e-6, "the slide starts as far away as before");
    }
    // During it: what the clip shows then. Setting what it already shows changes nothing.
    let shown = val(&s, id, "transform/position", t(2.1))[0];
    set(&mut s, 2.1, shown);
    assert!((rest(&s) - 420.0).abs() < 1e-6, "{}", rest(&s));
    set(&mut s, 2.1, shown + 50.0);
    assert!((rest(&s) - 470.0).abs() < 1e-6, "{}", rest(&s));
    // prop.get tells both, and which keys are the animation's.
    let r = s.execute("prop.get", json!({"layer": id.0, "path": "transform/position"})).unwrap();
    assert!((r["own"][0].as_f64().unwrap() - 470.0).abs() < 1e-6, "{r}");
    assert!(r["keys"].as_array().unwrap().iter().all(|k| k["animation"] == true), "{r}");
    // Taking the animation off leaves no key behind.
    apply(&mut s, id, "none", "in", json!({}));
    assert!(keys(&s, id, "transform/position").is_empty());
    assert!((rest(&s) - 470.0).abs() < 1e-6);
}

/// A key put where the animation has one is the clip's own key: the animation is added on top.
#[test]
fn a_key_at_the_clip_start_is_kept_under_the_animation() {
    let (mut s, id) = session();
    let y = val(&s, id, "transform/position", t(5.0))[1];
    apply(&mut s, id, "slide.left", "in", json!({"duration": 0.5}));
    let key = |s: &mut Session, at: f64, x: f64| {
        s.execute("prop.addKey", json!({"layer": id.0, "path": "transform/position", "time": at, "timeBase": "comp", "value": [x, y]})).unwrap();
    };
    key(&mut s, 2.0, 200.0);
    key(&mut s, 6.0, 500.0);
    let own =
        |s: &mut Session, at: f64| s.execute("prop.get", json!({"layer": id.0, "path": "transform/position", "time": at})).unwrap()["own"][0].as_f64().unwrap();
    assert!((own(&mut s, 2.0) - 200.0).abs() < 1e-6, "{}", own(&mut s, 2.0));
    assert!((val(&s, id, "transform/position", t(6.0))[0] - 500.0).abs() < 1e-6);
    apply(&mut s, id, "none", "in", json!({}));
    let left: Vec<f64> = keys(&s, id, "transform/position").iter().map(|k| k.value.components()[0]).collect();
    assert_eq!(left, [200.0, 500.0]);
}

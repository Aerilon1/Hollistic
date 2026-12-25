//! The NLE-only checklist at the
//! engine level. Each test drives, on a clip of a **sequence** (Edit view), the commands the
//! layer timeline calls today and the Edit-view UI will call after Phase C, so Phase C can build on
//! them and Phase E can't remove one by accident. Tests marked `#[ignore = "phase C: …"]` name a
//! command the Edit view still lacks; Phase C makes them pass and removes the `ignore`.

use effectcraft_keyframe::{Interp, Value as KV};
use effectcraft_project::edit_sequence::{self, BarKind};
use effectcraft_project::{Layer, LayerId, LayerSource, MatteKind};
use effectcraft_time::Tick;
use serde_json::{Value, json};

use effectcraft_engine::Session;

use super::tests_golden_renders::{build_golden, ex, keys, layer_of, session, set};

/// A sequence (Edit view), 640×360, 30 fps, 20 s.
fn seq() -> Session {
    let mut s = session();
    ex(&mut s, "project.setup", json!({"name": "Checklist", "width": 640, "height": 360, "frameRate": 30, "duration": 20, "kind": "sequence"}));
    assert!(s.active_comp().unwrap().edit.is_some(), "project.setup makes a sequence");
    s
}

/// A solid clip on video track `lane` (0 = V1) over `[a, b)` seconds.
fn solid(s: &mut Session, lane: u64, a: f64, b: f64, color: &str) -> u64 {
    layer_of(&ex(s, "clip.addLayer", json!({"kind": "solid", "color": color, "lane": lane, "time": a, "duration": b - a})))
}

fn layer(s: &Session, id: u64) -> Layer {
    s.active_comp().unwrap().layer(LayerId(id)).unwrap_or_else(|| panic!("no layer {id}")).clone()
}

fn prop_keys(s: &Session, id: u64, path: &str) -> Vec<effectcraft_keyframe::Keyframe> {
    layer(s, id).props.prop(path).unwrap_or_else(|| panic!("no {path}")).keys.clone()
}

fn select_keys(s: &mut Session, id: u64, path: &str, times: &[f64]) {
    let keys: Vec<Value> = times.iter().map(|t| json!({"layer": id, "path": path, "time": t})).collect();
    ex(s, "keys.select", json!({"keys": keys}));
}

/// Which lane kind the sequence layout puts a layer on.
fn bar_kind(s: &Session, id: u64) -> Option<BarKind> {
    let comp = s.active_comp().unwrap();
    edit_sequence::layout(&s.project, comp).bars.iter().find(|b| b.layer == LayerId(id) && b.kind != BarKind::Audio).map(|b| b.kind)
}

fn secs(t: Tick) -> f64 {
    (t.seconds() * 1000.0).round() / 1000.0
}

// ------------------------------------------------------------------------------- C1 keyframes

/// C1: add keyframes to a clip, select them, Easy Ease, interpolation, hold, velocity, move.
#[test]
fn c1_keyframes_on_a_clip_ease_interpolate_and_move() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    keys(&mut s, a, "transform/opacity", &[(0.0, json!(0)), (1.0, json!(100)), (2.0, json!(50))]);
    assert_eq!(prop_keys(&s, a, "transform/opacity").len(), 3);

    select_keys(&mut s, a, "transform/opacity", &[0.0, 1.0, 2.0]);
    ex(&mut s, "keys.easyEase", json!({}));
    for k in prop_keys(&s, a, "transform/opacity") {
        assert_eq!((k.in_interp, k.out_interp), (Interp::Bezier, Interp::Bezier), "Easy Ease");
        assert!((k.out_ease[0].influence - 1.0 / 3.0).abs() < 1e-3, "influence is a fraction: {:?}", k.out_ease);
    }

    ex(&mut s, "keys.interpolation", json!({"interpolation": "linear"}));
    assert!(prop_keys(&s, a, "transform/opacity").iter().all(|k| k.in_interp == Interp::Linear && k.out_interp == Interp::Linear));
    ex(&mut s, "keys.toggleHold", json!({}));
    assert!(prop_keys(&s, a, "transform/opacity").iter().all(|k| k.out_interp == Interp::Hold), "Toggle Hold");
    ex(&mut s, "keys.toggleHold", json!({}));

    ex(&mut s, "keys.interpolation", json!({"interpolation": "bezier"}));
    ex(&mut s, "keys.velocity", json!({"outInfluence": 75, "inInfluence": 20}));
    let k = &prop_keys(&s, a, "transform/opacity")[1];
    assert!((k.out_ease[0].influence - 0.75).abs() < 1e-6 && (k.in_ease[0].influence - 0.2).abs() < 1e-6, "{k:?}");

    ex(&mut s, "keys.move", json!({"delta": 0.5}));
    let times: Vec<f64> = prop_keys(&s, a, "transform/opacity").iter().map(|k| secs(k.time)).collect();
    assert_eq!(times, [0.5, 1.5, 2.5]);
}

/// C1: copy keyframes from one clip and paste them onto another; time-reverse; delete.
#[test]
fn c1_keyframes_copy_paste_reverse_delete_between_clips() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    let b = solid(&mut s, 1, 0.0, 5.0, "#00ff00");
    keys(&mut s, a, "transform/rotation", &[(0.0, json!(0)), (2.0, json!(90))]);
    select_keys(&mut s, a, "transform/rotation", &[0.0, 2.0]);
    ex(&mut s, "keys.copy", json!({}));
    ex(&mut s, "keys.paste", json!({"layers": [b], "path": "transform/rotation", "time": 1.0}));
    let pasted: Vec<(f64, Value)> = prop_keys(&s, b, "transform/rotation").iter().map(|k| (secs(k.time), json!(k.value))).collect();
    assert_eq!(pasted.len(), 2, "{pasted:?}");
    assert_eq!(pasted[0].0, 1.0);
    assert_eq!(pasted[1].0, 3.0);

    select_keys(&mut s, a, "transform/rotation", &[0.0, 2.0]);
    ex(&mut s, "keys.timeReverse", json!({}));
    let rev = prop_keys(&s, a, "transform/rotation");
    assert_eq!(rev[0].value, KV::Scalar(90.0), "time-reversed: {rev:?}");

    select_keys(&mut s, a, "transform/rotation", &[0.0]);
    ex(&mut s, "keys.delete", json!({}));
    assert_eq!(prop_keys(&s, a, "transform/rotation").len(), 1);
}

// --------------------------------------------------------------------------- C2 graph editor

/// C2: the graph editor's numbers: a key's ease speed and influence per side, and a time-remap
/// curve on a clip.
#[test]
fn c2_ease_speed_influence_and_time_remap_curve_on_a_clip() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    keys(&mut s, a, "transform/scale", &[(0.0, json!([100, 100])), (2.0, json!([200, 200]))]);
    ex(&mut s, "keys.setEase", json!({"layer": a, "path": "transform/scale", "time": 0.0, "side": "out", "speed": 10, "influence": 60}));
    let k = &prop_keys(&s, a, "transform/scale")[0];
    assert_eq!(k.out_interp, Interp::Bezier);
    assert!((k.out_ease[0].influence - 0.6).abs() < 1e-6 && (k.out_ease[0].speed - 10.0).abs() < 1e-6, "{k:?}");

    let m = ex(&mut s, "file.import", json!({"paths": ["/c/m.mp4"]}))["items"][0].as_u64().unwrap();
    let c = layer_of(&ex(&mut s, "clip.add", json!({"item": m, "lane": 1, "time": 0.0, "in": 0.0, "out": 4.0})));
    ex(&mut s, "clip.enableTimeRemap", json!({"layers": [c], "value": true}));
    let before = prop_keys(&s, c, "timeRemap").len();
    assert!(before >= 2, "time remapping starts with keys at the ends");
    keys(&mut s, c, "timeRemap", &[(1.0, json!(3.0))]);
    assert_eq!(prop_keys(&s, c, "timeRemap").len(), before + 1);
}

// ------------------------------------------------------------------------ C3 property outline

/// C3: masks on a clip: add, mode, invert, feather, opacity, expansion, remove.
#[test]
fn c3_masks_on_a_clip() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#ff8000");
    ex(&mut s, "layer.addMask", json!({"layer": a, "shape": "rect", "rect": [10, 10, 200, 100]}));
    ex(&mut s, "layer.addMask", json!({"layer": a, "shape": "ellipse", "rect": [50, 20, 80, 80], "mode": "Subtract"}));
    ex(&mut s, "layer.setMask", json!({"layer": a, "mask": 1, "mode": "Intersect", "inverted": true}));
    set(&mut s, a, "masks/#2/feather", json!([12, 12]));
    set(&mut s, a, "masks/#2/opacity", json!(50));
    set(&mut s, a, "masks/#1/expansion", json!(-4));
    let l = layer(&s, a);
    assert_eq!(l.props.group("masks").unwrap().groups().count(), 2);
    assert_eq!(l.props.prop("masks/#2/feather").unwrap().value, KV::Vec2([12.0, 12.0]));
    let tree = ex(&mut s, "layer.tree", json!({"layer": a})).to_string();
    assert!(tree.contains("Intersect") && tree.contains("Subtract"), "mask modes in the tree: {tree:.400}");
    ex(&mut s, "layer.mask.remove", json!({"layer": a, "mask": 2}));
    assert_eq!(layer(&s, a).props.group("masks").unwrap().groups().count(), 1);
}

/// C3: a title clip's text animator: add one, add a property and a wiggly selector, key its range.
#[test]
fn c3_text_animator_on_a_title_clip() {
    let mut s = seq();
    let t = layer_of(&ex(&mut s, "clip.addTitle", json!({"text": "Checklist", "time": 0.0, "duration": 4.0, "lane": 0})));
    ex(&mut s, "layer.addTextAnimator", json!({"layer": t, "properties": ["position"]}));
    ex(&mut s, "layer.addTextAnimatorProperty", json!({"layer": t, "animator": 1, "property": "opacity"}));
    ex(&mut s, "text.addSelector", json!({"layer": t, "animator": 1, "kind": "wiggly"}));
    set(&mut s, t, "text/animators/#1/properties/opacity", json!(0));
    keys(&mut s, t, "text/animators/#1/selectors/#1/start", &[(0.0, json!(0)), (2.0, json!(100))]);
    let l = layer(&s, t);
    let anim = l.props.group("text/animators").unwrap().groups().next().unwrap();
    assert_eq!(anim.group("selectors").unwrap().groups().count(), 2, "range + wiggly selector");
    assert!(l.props.prop("text/animators/#1/properties/position").is_some());
}

/// C3: shape groups on a shape clip: fill, stroke and trim paths.
#[test]
fn c3_shape_groups_on_a_shape_clip() {
    let mut s = seq();
    let sh = layer_of(&ex(&mut s, "clip.addLayer", json!({"kind": "shape", "shape": "star", "color": "#ffd000", "lane": 0, "time": 0.0, "duration": 4.0})));
    let trim = ex(&mut s, "layer.addShapeItem", json!({"layer": sh, "kind": "trim"}));
    let path = trim["path"].as_str().unwrap().to_string();
    keys(&mut s, sh, &format!("{path}/end"), &[(0.0, json!(0)), (2.0, json!(100))]);
    ex(&mut s, "layer.addShapeItem", json!({"layer": sh, "kind": "stroke"}));
    let r = ex(&mut s, "shape.fillStroke", json!({"layers": [sh], "stroke": "#202020", "strokeWidth": 5}));
    assert_eq!(r["strokeWidth"], json!(5.0), "{r}");
}

/// C3: camera options (zoom, depth of field) on a camera in a sequence.
#[test]
fn c3_camera_options_in_a_sequence() {
    let mut s = seq();
    let cam = layer_of(&ex(&mut s, "layer.newCamera", json!({"name": "Cam", "preset": "50mm"})));
    set(&mut s, cam, "cameraOptions/zoom", json!(1200));
    set(&mut s, cam, "cameraOptions/dof", json!(true));
    keys(&mut s, cam, "cameraOptions/focusDistance", &[(0.0, json!(800)), (2.0, json!(1200))]);
    assert_eq!(layer(&s, cam).props.prop("cameraOptions/zoom").unwrap().value, KV::Scalar(1200.0));
}

// --------------------------------------------------------------------- C4 expressions & reset

/// C4: add, disable, clear an expression on a clip property; reset; separate dimensions.
#[test]
fn c4_expressions_and_property_reset_on_a_clip() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#00a0ff");
    ex(&mut s, "prop.setExpression", json!({"layer": a, "path": "transform/rotation", "expression": "time * 90"}));
    let at = |s: &mut Session, t: f64| ex(s, "prop.get", json!({"layer": a, "path": "transform/rotation", "time": t}));
    let v = at(&mut s, 1.0);
    assert!(v.to_string().contains("90"), "the expression drives the value: {v}");
    assert!(layer(&s, a).props.prop("transform/rotation").unwrap().expr.as_ref().is_some_and(|e| e.enabled));
    ex(&mut s, "prop.setExpression", json!({"layer": a, "path": "transform/rotation", "enabled": false}));
    assert!(layer(&s, a).props.prop("transform/rotation").unwrap().expr.as_ref().is_some_and(|e| !e.enabled));
    ex(&mut s, "prop.setExpression", json!({"layer": a, "path": "transform/rotation", "expression": ""}));
    assert!(layer(&s, a).props.prop("transform/rotation").unwrap().expr.as_ref().is_none_or(|e| e.text.is_empty()), "cleared");

    set(&mut s, a, "transform/opacity", json!(30));
    ex(&mut s, "prop.reset", json!({"layer": a, "path": "transform/opacity"}));
    assert_eq!(layer(&s, a).props.prop("transform/opacity").unwrap().value, KV::Scalar(100.0));

    ex(&mut s, "layer.select", json!({"layers": [a]}));
    ex(&mut s, "prop.separateDimensions", json!({"layer": a, "value": true}));
    assert!(layer(&s, a).props.prop("transform/positionX").is_some(), "Separate Dimensions");
}

// ------------------------------------------------------------------------ C5 clip attributes

/// C5: parent a clip to another, set a track matte (alpha, luma), blend mode, and switches.
#[test]
fn c5_parent_matte_blend_and_switches_on_clips() {
    let mut s = seq();
    let base = solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    let matte = solid(&mut s, 1, 0.0, 5.0, "#ffffff");
    let child = solid(&mut s, 2, 0.0, 5.0, "#0000ff");

    ex(&mut s, "layer.setParent", json!({"layers": [child], "parent": base}));
    assert_eq!(layer(&s, child).parent, Some(LayerId(base)));
    ex(&mut s, "layer.setParent", json!({"layers": [child], "parent": null}));
    assert_eq!(layer(&s, child).parent, None);

    ex(&mut s, "layer.setTrackMatte", json!({"layer": base, "matte": matte, "kind": "alpha"}));
    let tm = layer(&s, base).track_matte.expect("a track matte");
    assert_eq!((tm.layer, tm.kind), (LayerId(matte), MatteKind::Alpha));
    ex(&mut s, "layer.setTrackMatte", json!({"layer": base, "matte": matte, "kind": "luma"}));
    assert_eq!(layer(&s, base).track_matte.map(|m| m.kind), Some(MatteKind::Luma));
    ex(&mut s, "layer.setTrackMatte", json!({"layer": base, "matte": null}));
    assert!(layer(&s, base).track_matte.is_none());

    ex(&mut s, "layer.setBlendMode", json!({"layers": [child], "mode": "Screen"}));
    assert_eq!(format!("{:?}", layer(&s, child).blend_mode), "Screen");

    for (sw, check) in [
        ("threeD", (|l: &Layer| l.switches.three_d) as fn(&Layer) -> bool),
        ("motionBlur", |l: &Layer| l.switches.motion_blur),
        ("fx", |l: &Layer| !l.switches.effects),
    ] {
        let v = sw != "fx";
        ex(&mut s, "layer.setSwitch", json!({"layers": [child], "switch": sw, "value": v}));
        assert!(check(&layer(&s, child)), "switch {sw}");
    }
    // Clips stay clips on their tracks.
    assert_eq!(bar_kind(&s, child), Some(BarKind::Video));
}

/// C5: "Use clip above as mask": the matte on the track above the clip.
#[test]
fn c5_track_matte_from_the_track_above() {
    let mut s = seq();
    let base = solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    let above = solid(&mut s, 1, 0.0, 5.0, "#ffffff");
    ex(&mut s, "layer.select", json!({"layers": [base]}));
    ex(&mut s, "layer.trackMatte", json!({"layers": [base], "op": "alpha"}));
    assert_eq!(layer(&s, base).track_matte.map(|m| m.layer), Some(LayerId(above)));
}

// --------------------------------------------------------------- C6 helpers, cameras, lights

/// C6: a Null, a Camera and a Light in a sequence go on the FX lane and can parent clips.
#[test]
fn c6_null_camera_light_in_a_sequence_go_on_the_fx_lane() {
    let mut s = seq();
    let clip = solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    let helper = layer_of(&ex(&mut s, "layer.newNull", json!({"name": "Helper"})));
    let cam = layer_of(&ex(&mut s, "layer.newCamera", json!({"name": "Cam"})));
    let light = layer_of(&ex(&mut s, "layer.newLight", json!({"kind": "Point", "name": "Lamp"})));
    for (id, src) in [(helper, "Null"), (cam, "Camera"), (light, "Light")] {
        assert!(format!("{:?}", layer(&s, id).source).starts_with(src), "{src}");
        assert_eq!(bar_kind(&s, id), Some(BarKind::Fx), "{src} on the FX lane");
    }
    // (`helper`, not `null`: inside `json!` that name is JSON null.)
    ex(&mut s, "layer.setParent", json!({"layers": [clip], "parent": helper}));
    assert_eq!(layer(&s, clip).parent, Some(LayerId(helper)));
    // A 3D clip lit by the light and seen through the camera stays a clip on V1.
    ex(&mut s, "layer.setSwitch", json!({"layers": [clip], "switch": "threeD", "value": true}));
    assert_eq!(bar_kind(&s, clip), Some(BarKind::Video));
    assert!(matches!(layer(&s, light).source, LayerSource::Light { .. }));
}

/// C6: the Edit view's New menu command (`clip.addLayer`) makes a Helper (Null), Camera and Light.
#[test]
fn c6_clip_add_layer_makes_null_camera_light() {
    let mut s = seq();
    for kind in ["null", "camera", "light"] {
        let id = layer_of(&ex(&mut s, "clip.addLayer", json!({"kind": kind, "time": 0.0, "duration": 4.0})));
        assert_eq!(bar_kind(&s, id), Some(BarKind::Fx), "{kind}");
        let l = layer(&s, id);
        assert!(l.clip.is_none(), "{kind}: on no track");
        assert_eq!((secs(l.in_point), secs(l.out_point)), (0.0, 4.0), "{kind}");
    }
    // Plain names; a light of the kind asked for; one undo step each.
    let comp = s.active_comp().unwrap();
    assert!(comp.layers.iter().any(|l| l.name == "Helper" && matches!(l.source, LayerSource::Null)));
    let n = s.history.undo.len();
    let lamp = layer_of(&ex(&mut s, "clip.addLayer", json!({"kind": "light", "light": "Point", "time": 2.0})));
    assert!(matches!(layer(&s, lamp).source, LayerSource::Light { kind: effectcraft_project::LightKind::Point }));
    assert_eq!(s.history.undo.len(), n + 1, "one undo step");
    assert!(s.execute("clip.addLayer", json!({"kind": "light", "light": "Torch"})).is_err());
}

// ------------------------------------------------------------- C7 entry points, C8 menus

/// C7: the commands behind "Open in Layer panel" and Paint work on a clip of a sequence.
#[test]
fn c7_open_layer_and_paint_on_a_clip() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#808080");
    ex(&mut s, "layer.select", json!({"layers": [a]}));
    let r = ex(&mut s, "layer.openLayer", json!({"layer": a}));
    assert_eq!(r["frontend"], "layer.openLayer", "the UI opens the Layer panel");
    ex(&mut s, "paint.stroke", json!({"layer": a, "points": [[10, 10], [100, 60]], "time": 0, "durationMode": "constant"}));
    assert!(layer(&s, a).props.group("effects").unwrap().groups().count() == 1, "a Paint effect holds the stroke");
}

/// C1/C7: keyframe-lane reveal: the commands that list a clip's animated properties.
#[test]
fn c7_keys_info_lists_a_clips_keyframes() {
    let mut s = seq();
    let a = solid(&mut s, 0, 0.0, 5.0, "#808080");
    keys(&mut s, a, "transform/position", &[(0.0, json!([0, 0])), (1.0, json!([100, 100]))]);
    select_keys(&mut s, a, "transform/position", &[0.0, 1.0]);
    let info = ex(&mut s, "keys.info", json!({}));
    assert!(info.to_string().contains("osition"), "{info}");
}

// --------------------------------------------------------------- opening older projects

/// A project saved while a sequence was shown in the Layer view (`layerView` in the file) opens,
/// and so does one whose `layerView` holds ids that aren't sequences or aren't ids.
#[test]
fn an_old_project_saved_in_layer_view_opens() {
    let dir = tempfile::tempdir().unwrap();
    let mut s = seq();
    solid(&mut s, 0, 0.0, 5.0, "#ff0000");
    let cid = s.active_comp_id().unwrap();
    let path = dir.path().join("old.json").to_string_lossy().to_string();
    ex(&mut s, "file.saveAs", json!({"path": path}));
    // Nothing writes `layerView` now; an older Hollistic did, for a sequence it showed
    // in the Layer view.
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    v["layerView"] = json!([cid.0]);
    let text = v.to_string();
    std::fs::write(&path, &text).unwrap();
    let before = s.render(cid, Tick::from_seconds_f64(1.0), effectcraft_render::RenderOpts { scale: 0.25, ..Default::default() });

    let mut t = session();
    ex(&mut t, "file.open", json!({"path": path}));
    assert!(t.project.comp(cid).is_some_and(|c| c.edit.is_some()), "still a sequence");
    let after = t.render(cid, Tick::from_seconds_f64(1.0), effectcraft_render::RenderOpts { scale: 0.25, ..Default::default() });
    assert!(before == after, "renders the same after reopening");

    // A hand-edited file: `layerView` with a missing id and junk.
    let mut v: Value = serde_json::from_str(&text).unwrap();
    v["layerView"] = json!([cid.0, 999_999, "junk"]);
    let odd = dir.path().join("odd.json").to_string_lossy().to_string();
    std::fs::write(&odd, v.to_string()).unwrap();
    let mut u = session();
    ex(&mut u, "file.open", json!({"path": odd}));
    assert!(u.project.comp(cid).is_some());
}

/// Phase B2 preview: the golden plain comps converted to sequences (`sequence.convert`, what
/// `sequence.view edit` does to a plain comp today) render the same frames. The B2 migration on
/// load must keep this true.
#[test]
fn plain_golden_comps_render_the_same_as_sequences() {
    let s0 = build_golden();
    let mut s = build_golden();
    let opts = effectcraft_render::RenderOpts { scale: 0.25, ..Default::default() };
    for name in ["Golden", "Golden 3D", "Golden Nest"] {
        let cid = s.project.items.values().find(|i| i.name == name).map(|i| i.id).unwrap();
        ex(&mut s, "comp.open", json!({"comp": cid.0}));
        ex(&mut s, "sequence.convert", json!({"comp": cid.0}));
        assert!(s.project.comp(cid).unwrap().edit.is_some(), "{name} is a sequence now");
        for t in [0.0, 0.5, 1.4, 2.2, 3.5] {
            let t = Tick::from_seconds_f64(t);
            assert!(s0.render(cid, t, opts) == s.render(cid, t, opts), "{name} renders differently as a sequence at {} s", t.seconds());
        }
    }
}

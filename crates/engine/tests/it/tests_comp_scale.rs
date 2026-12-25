//! `comp.scale` and `comp.upscale` (commands/comp_scale.rs).

use effectcraft_color::Label;
use effectcraft_keyframe::{Ease, Interp, Keyframe, Value as KValue};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Footage, FootageKind, FrameProcess, Guide, ItemId, ItemKind, LayerId, LayerSource, LightKind, Node, Project, Solid};
use effectcraft_time::{FrameRate, Tick};
use serde_json::json;

use effectcraft_engine::Session;

fn secs(x: f64) -> Tick {
    Tick::from_seconds_f64(x)
}

fn v3(p: &Project, cid: ItemId, l: LayerId, path: &str) -> [f64; 3] {
    match &p.comp(cid).unwrap().layer(l).unwrap().props.prop(path).unwrap().value {
        KValue::Vec3(v) => *v,
        KValue::Vec2(v) => [v[0], v[1], 0.0],
        KValue::Scalar(v) => [*v, 0.0, 0.0],
        other => panic!("{other:?}"),
    }
}

fn scalar(p: &Project, cid: ItemId, l: LayerId, path: &str) -> f64 {
    v3(p, cid, l, path)[0]
}

fn close(a: [f64; 3], b: [f64; 3]) -> bool {
    a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9)
}

/// A 1920×1080 comp. Returns the session and the comp.
fn session(w: u32, h: u32) -> (Session, ItemId) {
    let mut s = Session::default();
    s.execute("comp.new", json!({"name": "Main", "width": w, "height": h, "frameRate": 24, "duration": 4})).unwrap();
    let cid = s.active_comp_id().unwrap();
    (s, cid)
}

/// Add a layer of `source` to `cid` (front), with `f` to set it up.
fn add(s: &mut Session, cid: ItemId, name: &str, source: LayerSource, size: (u32, u32), f: impl FnOnce(&mut effectcraft_project::Layer)) -> LayerId {
    s.edit("add", None, |p, _| {
        let comp = p.comp(cid).unwrap().clone();
        let mut l = build::layer(p, &comp, name, source, size, None);
        f(&mut l);
        let id = l.id;
        p.comp_mut(cid).unwrap().layers.insert(0, l);
        Ok(id)
    })
    .unwrap()
}

fn solid(s: &mut Session, w: u32, h: u32, color: [f32; 3]) -> ItemId {
    s.edit("solid", None, |p, _| Ok(p.add_item("solid", Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 })))).unwrap()
}

fn set3(l: &mut effectcraft_project::Layer, path: &str, v: [f64; 3]) {
    l.props.prop_mut(path).unwrap().value = KValue::Vec3(v);
}

/// Unparented layers: Position (values, keys, spatial tangents, ease speeds) and Scale × the
/// factor; Anchor, masks and effect points stay (layer space); parented layers don't change
/// (the parent's scale carries them). One undo step.
#[test]
fn comp_scale_positions_scale_and_layer_space() {
    let (mut s, cid) = session(1920, 1080);
    let red = solid(&mut s, 200, 100, [1.0, 0.0, 0.0]);
    let parent = add(&mut s, cid, "parent", LayerSource::Solid { item: red }, (200, 100), |l| {
        let p = l.props.prop_mut("transform/position").unwrap();
        let mut a = Keyframe::new(secs(0.0), KValue::Vec3([100.0, 200.0, 0.0]));
        a.spatial_out = [50.0, 10.0, 0.0];
        a.out_interp = Interp::Bezier;
        a.out_ease = vec![Ease { speed: 300.0, influence: 0.4 }];
        let mut b = Keyframe::new(secs(1.0), KValue::Vec3([900.0, 500.0, 0.0]));
        b.spatial_in = [-20.0, -30.0, 0.0];
        b.in_interp = Interp::Bezier;
        b.in_ease = vec![Ease { speed: 0.0, influence: 0.5 }];
        p.keys = vec![a, b];
        set3(l, "transform/scale", [50.0, 80.0, 100.0]);
        set3(l, "transform/anchor", [100.0, 50.0, 0.0]);
    });
    let child = add(&mut s, cid, "child", LayerSource::Solid { item: red }, (200, 100), |l| {
        l.parent = Some(parent);
        set3(l, "transform/position", [10.0, 20.0, 0.0]);
    });
    s.execute("layer.addMask", json!({"layer": parent.0, "shape": "rect"})).unwrap();
    let mask_before = s.project.comp(cid).unwrap().layer(parent).unwrap().props.sub("masks").cloned();
    let steps = s.history.undo.len();
    let r = s.execute("comp.scaleLayers", json!({"width": 3840, "height": 2160})).unwrap();
    assert_eq!(r["factor"], json!(2.0));
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    let c = s.project.comp(cid).unwrap();
    assert_eq!((c.width, c.height), (3840, 2160));
    let l = c.layer(parent).unwrap();
    let pos = l.props.prop("transform/position").unwrap();
    assert_eq!(pos.keys[0].value, KValue::Vec3([200.0, 400.0, 0.0]));
    assert_eq!(pos.keys[1].value, KValue::Vec3([1800.0, 1000.0, 0.0]));
    assert_eq!(pos.keys[0].spatial_out, [100.0, 20.0, 0.0]);
    assert_eq!(pos.keys[1].spatial_in, [-40.0, -60.0, 0.0]);
    assert_eq!(pos.keys[0].out_ease[0].speed, 600.0, "ease speeds in px/s scale too");
    assert_eq!(pos.keys[0].out_ease[0].influence, 0.4);
    assert!(close(v3(&s.project, cid, parent, "transform/scale"), [100.0, 160.0, 200.0]));
    assert!(close(v3(&s.project, cid, parent, "transform/anchor"), [100.0, 50.0, 0.0]), "anchor in layer space");
    assert_eq!(s.project.comp(cid).unwrap().layer(parent).unwrap().props.sub("masks").cloned(), mask_before, "masks in layer space");
    assert!(close(v3(&s.project, cid, child, "transform/position"), [10.0, 20.0, 0.0]), "a child isn't scaled twice");
    assert!(close(v3(&s.project, cid, child, "transform/scale"), [100.0; 3]));
    // Undo puts it all back.
    s.execute("edit.undo", json!({})).unwrap();
    let c = s.project.comp(cid).unwrap();
    assert_eq!((c.width, c.height), (1920, 1080));
    assert!(close(v3(&s.project, cid, parent, "transform/scale"), [50.0, 80.0, 100.0]));
}

/// Cameras and lights: Position and Point of Interest × the factor (z too), every camera's Zoom,
/// Focus Distance and Aperture, the lights' pixel measures; 3D layers' z; shape layers get
/// Continuously Rasterize; guides move.
#[test]
fn comp_scale_cameras_lights_3d_shapes_and_guides() {
    let (mut s, cid) = session(1920, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let cam = add(&mut s, cid, "cam", LayerSource::Camera, (0, 0), |_| {});
    let light = add(&mut s, cid, "light", LayerSource::Light { kind: LightKind::Spot }, (0, 0), |_| {});
    let layer3d = add(&mut s, cid, "3d", LayerSource::Solid { item: red }, (100, 100), |l| {
        l.switches.three_d = true;
        set3(l, "transform/position", [960.0, 540.0, 300.0]);
    });
    let shape = s.execute("layer.newShape", json!({"kind": "rect", "size": [100, 100]})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    s.edit("guides", None, |p, _| {
        p.comp_mut(cid).unwrap().guides =
            vec![Guide { vertical: true, position: 100.0, percent: false }, Guide { vertical: false, position: 50.0, percent: false }];
        Ok(())
    })
    .unwrap();
    let before = s.project.clone();
    s.execute("comp.scaleLayers", json!({"factor": 2})).unwrap();
    let p = &s.project;
    for (l, path) in
        [(cam, "transform/position"), (cam, "transform/poi"), (light, "transform/position"), (light, "transform/poi"), (layer3d, "transform/position")]
    {
        let b = v3(&before, cid, l, path);
        assert!(close(v3(p, cid, l, path), [b[0] * 2.0, b[1] * 2.0, b[2] * 2.0]), "{path}");
    }
    for path in ["cameraOptions/zoom", "cameraOptions/focusDistance", "cameraOptions/aperture"] {
        assert!((scalar(p, cid, cam, path) - 2.0 * scalar(&before, cid, cam, path)).abs() < 1e-9, "{path}");
    }
    for path in ["lightOptions/radius", "lightOptions/falloffDistance"] {
        assert!((scalar(p, cid, light, path) - 2.0 * scalar(&before, cid, light, path)).abs() < 1e-9, "{path}");
    }
    assert!((scalar(p, cid, light, "lightOptions/coneAngle") - scalar(&before, cid, light, "lightOptions/coneAngle")).abs() < 1e-9);
    assert!(close(v3(p, cid, layer3d, "transform/scale"), [200.0; 3]), "z scale too");
    let c = p.comp(cid).unwrap();
    assert!(c.layer(shape).unwrap().switches.collapse, "shapes are continuously rasterised");
    assert_eq!(c.guides.iter().map(|g| g.position).collect::<Vec<_>>(), [200.0, 100.0]);
}

/// Another aspect: one factor (contain: the old frame fits), centred by the margin; separated
/// position dimensions; expressions are reported, not changed.
#[test]
fn comp_scale_another_aspect_separated_dimensions_and_expressions() {
    let (mut s, cid) = session(1440, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let a = add(&mut s, cid, "a", LayerSource::Solid { item: red }, (100, 100), |l| set3(l, "transform/position", [0.0, 0.0, 0.0]));
    let b = add(&mut s, cid, "b", LayerSource::Solid { item: red }, (100, 100), |l| {
        let mut next = 1_000_000;
        let mut ids = Ids(&mut next);
        let px = ids.prop("positionX", "X Position", KValue::Scalar(720.0));
        let py = ids.prop("positionY", "Y Position", KValue::Scalar(540.0));
        let tr = l.props.sub_mut("transform").unwrap();
        tr.children.extend([Node::Prop(px), Node::Prop(py)]);
        tr.get_mut("scale").unwrap().expr = Some(effectcraft_project::Expression { text: "[50,50,50]".into(), enabled: true });
    });
    let r = s.execute("comp.scaleLayers", json!({"width": 3840, "height": 2160})).unwrap();
    assert_eq!(r["factor"], json!(2.0));
    assert!(r["warnings"].as_array().unwrap().iter().any(|w| w.as_str().unwrap().contains("expression")), "{r}");
    let p = &s.project;
    assert!(close(v3(p, cid, a, "transform/position"), [480.0, 0.0, 0.0]), "the old top-left corner lands at the margin");
    assert_eq!(scalar(p, cid, b, "transform/positionX"), 720.0 * 2.0 + 480.0);
    assert_eq!(scalar(p, cid, b, "transform/positionY"), 1080.0);
    assert_eq!(p.comp(cid).unwrap().layer(b).unwrap().props.prop("transform/scale").unwrap().expr.as_ref().unwrap().text, "[50,50,50]");
    // Cover fills the frame (3840 / 1440) and crops top and bottom.
    let (mut s, cid) = session(1440, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let a = add(&mut s, cid, "a", LayerSource::Solid { item: red }, (100, 100), |l| set3(l, "transform/position", [720.0, 540.0, 0.0]));
    s.execute("comp.scaleLayers", json!({"width": 3840, "height": 2160, "fit": "cover"})).unwrap();
    let pos = v3(&s.project, cid, a, "transform/position");
    assert!((pos[0] - 1920.0).abs() < 1e-9 && (pos[1] - 1080.0).abs() < 1e-9, "the centre stays the centre: {pos:?}");
}

/// A precomp in a comp, and a comp that uses `Inner` elsewhere: returns (session, main, inner,
/// precomp layer in main, layer in inner).
fn with_precomp(shared: bool) -> (Session, ItemId, ItemId, LayerId, LayerId) {
    let (mut s, cid) = session(1920, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let (inner, inner_layer) = s
        .edit("inner", None, |p, _| {
            let ic = effectcraft_project::Comp::new(800, 600, FrameRate::FPS_24, secs(4.0));
            let id = p.add_item("Inner", Label::Sandstone, None, ItemKind::Comp(ic.clone().into()));
            let mut l = build::layer(p, &ic, "box", LayerSource::Solid { item: red }, (100, 100), None);
            l.props.prop_mut("transform/position").unwrap().value = KValue::Vec3([100.0, 150.0, 0.0]);
            let lid = l.id;
            p.comp_mut(id).unwrap().layers.push(l);
            if shared {
                let oc = effectcraft_project::Comp::new(800, 600, FrameRate::FPS_24, secs(4.0));
                let other = p.add_item("Other", Label::Sandstone, None, ItemKind::Comp(oc.clone().into()));
                let ol = build::layer(p, &oc, "Inner", LayerSource::Comp { item: id }, (800, 600), None);
                p.comp_mut(other).unwrap().layers.push(ol);
            }
            Ok((id, lid))
        })
        .unwrap();
    let pl = add(&mut s, cid, "Inner", LayerSource::Comp { item: inner }, (800, 600), |l| set3(l, "transform/position", [500.0, 400.0, 0.0]));
    s.execute("layer.addMask", json!({"layer": pl.0, "shape": "rect"})).unwrap();
    (s, cid, inner, pl, inner_layer)
}

fn mask_vertex(p: &Project, cid: ItemId, l: LayerId) -> [f64; 2] {
    let m = p.comp(cid).unwrap().layer(l).unwrap().props.sub("masks").unwrap().groups().next().unwrap().get("path").unwrap();
    match &m.value {
        KValue::Path(path) => path.vertices[1],
        other => panic!("{other:?}"),
    }
}

/// Without `recursive` the precomp keeps its size and its layer is scaled like any layer; with it
/// the precomp is resized and scaled too, and its layer keeps its Scale with its Anchor and
/// masks scaled (its layer space grew); a precomp another comp uses is not scaled.
#[test]
fn comp_scale_precomps() {
    let (mut s, cid, inner, pl, il) = with_precomp(false);
    let anchor = v3(&s.project, cid, pl, "transform/anchor");
    let mv = mask_vertex(&s.project, cid, pl);
    let r = s.execute("comp.scaleLayers", json!({"factor": 2})).unwrap();
    assert!(r["warnings"].to_string().contains("precomp"), "{r}");
    let p = &s.project;
    assert_eq!((p.comp(inner).unwrap().width, p.comp(inner).unwrap().height), (800, 600));
    assert!(close(v3(p, cid, pl, "transform/scale"), [200.0; 3]));
    assert!(close(v3(p, cid, pl, "transform/anchor"), anchor));
    assert!(close(v3(p, inner, il, "transform/position"), [100.0, 150.0, 0.0]));

    let (mut s, cid, inner, pl, il) = with_precomp(false);
    let r = s.execute("comp.scaleLayers", json!({"factor": 2, "recursive": true})).unwrap();
    assert_eq!(r["comps"].as_array().unwrap().len(), 2);
    let p = &s.project;
    assert_eq!((p.comp(inner).unwrap().width, p.comp(inner).unwrap().height), (1600, 1200));
    assert!(close(v3(p, inner, il, "transform/position"), [200.0, 300.0, 0.0]));
    assert!(close(v3(p, inner, il, "transform/scale"), [200.0; 3]));
    assert!(close(v3(p, cid, pl, "transform/scale"), [100.0; 3]), "its source is bigger already");
    assert!(close(v3(p, cid, pl, "transform/position"), [1000.0, 800.0, 0.0]));
    assert!(close(v3(p, cid, pl, "transform/anchor"), [anchor[0] * 2.0, anchor[1] * 2.0, 0.0]));
    assert_eq!(mask_vertex(p, cid, pl), [mv[0] * 2.0, mv[1] * 2.0], "masks follow the larger layer space");

    let (mut s, cid, inner, pl, _) = with_precomp(true);
    let r = s.execute("comp.scaleLayers", json!({"factor": 2, "recursive": true})).unwrap();
    assert_eq!(r["skipped"], json!([inner.0]));
    assert_eq!(s.project.comp(inner).unwrap().width, 800, "another comp uses it");
    assert!(close(v3(&s.project, cid, pl, "transform/scale"), [200.0; 3]));
}

/// A comp scaled 2× and rendered at its new size looks like the old comp rendered and enlarged
/// 2× (bilinear): the layout is the same (text and shapes are sharper, so edges differ a little).
#[test]
fn comp_scale_render_matches_an_enlarged_render() {
    let (mut s, cid) = session(96, 54);
    s.edit("bg", None, |p, _| {
        p.comp_mut(cid).unwrap().background = [0.0, 0.0, 0.0];
        Ok(())
    })
    .unwrap();
    let red = solid(&mut s, 30, 16, [1.0, 0.2, 0.1]);
    let blue = solid(&mut s, 10, 10, [0.1, 0.3, 1.0]);
    let a = add(&mut s, cid, "a", LayerSource::Solid { item: red }, (30, 16), |l| {
        set3(l, "transform/position", [30.0, 20.0, 0.0]);
        set3(l, "transform/scale", [120.0, 80.0, 100.0]);
        l.props.prop_mut("transform/rotation").unwrap().value = KValue::Scalar(25.0);
    });
    add(&mut s, cid, "b", LayerSource::Solid { item: blue }, (10, 10), |l| {
        l.parent = Some(a);
        set3(l, "transform/position", [28.0, 14.0, 0.0]);
    });
    s.execute("layer.newShape", json!({"kind": "ellipse", "size": [20, 14], "position": [70, 36], "fill": "#33ff66"})).unwrap();
    s.execute("layer.newText", json!({"text": "Hi", "position": [52, 48], "size": 14, "fill": "#ffffff"})).unwrap();
    let before = effectcraft_render::render_frame(&s.project, cid, Tick::ZERO, 1.0);
    s.execute("comp.scaleLayers", json!({"factor": 2})).unwrap();
    let after = effectcraft_render::render_frame(&s.project, cid, Tick::ZERO, 1.0);
    assert_eq!((after.width, after.height), (192, 108));
    let up = effectcraft_raster::warp::resample(&before, 192, 108);
    let n = (up.data.len() * 4) as f32;
    let diff: f32 = up.data.iter().zip(&after.data).map(|(a, b)| (0..4).map(|c| (a[c] - b[c]).abs()).sum::<f32>()).sum::<f32>() / n;
    let ink = |img: &effectcraft_raster::Image| img.data.iter().map(|p| p[3]).sum::<f32>();
    assert!(diff < 0.02, "mean difference {diff}");
    assert!((ink(&up) - ink(&after)).abs() / ink(&after) < 0.03, "coverage {} vs {}", ink(&up), ink(&after));
    // The measure sees a wrong layout: the anchors scaled as well (the plan's first idea) puts
    // every layer elsewhere.
    s.execute("edit.undo", json!({})).unwrap();
    s.execute("comp.scaleLayers", json!({"factor": 2})).unwrap();
    s.edit("anchors too", None, |p, _| {
        for l in &mut p.comp_mut(cid).unwrap().layers {
            if let Some(KValue::Vec3(a)) = l.props.prop_mut("transform/anchor").map(|a| &mut a.value) {
                a[0] *= 2.0;
                a[1] *= 2.0;
            }
        }
        Ok(())
    })
    .unwrap();
    let wrong = effectcraft_render::render_frame(&s.project, cid, Tick::ZERO, 1.0);
    let wrong_diff: f32 = up.data.iter().zip(&wrong.data).map(|(a, b)| (0..4).map(|c| (a[c] - b[c]).abs()).sum::<f32>()).sum::<f32>() / n;
    eprintln!("layout difference {diff}, wrong layout {wrong_diff}");
    assert!(wrong_diff > 5.0 * diff.max(0.01), "{wrong_diff} vs {diff}");
}

fn footage(s: &mut Session, name: &str, w: u32, h: u32) -> ItemId {
    s.edit("footage", None, |p, _| {
        let f = Footage {
            path: format!("{name}.mov"),
            kind: FootageKind::Video,
            width: w,
            height: h,
            frame_rate: FrameRate::FPS_24,
            duration: Tick::from_seconds_f64(2.0),
            has_video: true,
            ai: vec![FrameProcess::Restore { method: "denoise".into(), params: Default::default() }],
            ..Default::default()
        };
        Ok(p.add_item(name, Label::Aqua, None, ItemKind::Footage(f)))
    })
    .unwrap()
}

fn chain(s: &Session, item: ItemId) -> Vec<FrameProcess> {
    match &s.project.item(item).unwrap().kind {
        ItemKind::Footage(f) => f.ai.clone(),
        _ => vec![],
    }
}

/// Model, Scale and Placement popup indexes of the leading AI Upscale on `layer`.
fn leading_upscale(s: &Session, cid: ItemId, layer: LayerId) -> Option<(u32, u32, u32)> {
    use effectcraft_project::GroupKind;
    let g = s
        .project
        .comp(cid)?
        .layer(layer)?
        .effects()?
        .groups()
        .find(|g| matches!(&g.kind, GroupKind::Effect { effect } if effect == effectcraft_effects::ai_upscale::ID))?;
    let e = |id: &str| match g.prop(id).map(|p| &p.value) {
        Some(KValue::Enum(i)) => *i,
        _ => u32::MAX,
    };
    Some((e("model"), e("scale"), e("placement")))
}

/// The tests that read or set the process-wide Auto resolver take turns.
static AUTO_TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Auto answers `id` for an upscaler (`None`: nothing installed).
struct AutoUpscaler(Option<&'static str>);
impl effectcraft_effects::ai_auto::AutoResolver for AutoUpscaler {
    fn resolve(&self, kind: effectcraft_effects::ai_auto::AutoKind) -> Option<effectcraft_effects::ai_auto::Resolved> {
        use effectcraft_effects::ai_auto::{AutoKind, Resolved, Why};
        (kind == AutoKind::Upscale)
            .then(|| Resolved { id: self.0.unwrap_or("compact").into(), why: if self.0.is_some() { Why::Default } else { Why::NothingInstalled } })
    }
}

fn with_auto<T>(r: AutoUpscaler, f: impl FnOnce() -> T) -> T {
    effectcraft_effects::ai_auto::set_resolver(Some(std::sync::Arc::new(r)));
    let out = f();
    effectcraft_effects::ai_auto::set_resolver(None);
    out
}

/// Upscale Composition to 4K: the comp (and its precomps) to 3840×2160 and Upscale 2× on the
/// footage they show (restoration steps kept), all in one undo step; footage layers end at 200 %.
#[test]
fn comp_upscale_scales_and_upscales_the_footage_in_one_step() {
    let _turn = AUTO_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let (mut s, cid, inner, pl, _) = with_precomp(false);
    let clip = footage(&mut s, "clip", 1920, 1080);
    let nested = footage(&mut s, "nested", 800, 600);
    let cl = add(&mut s, cid, "clip", LayerSource::Footage { item: clip }, (1920, 1080), |_| {});
    add(&mut s, inner, "nested", LayerSource::Footage { item: nested }, (800, 600), |_| {});
    let steps = s.history.undo.len();
    let r = with_auto(AutoUpscaler(Some("compact")), || s.execute("comp.upscale", json!({}))).unwrap();
    assert_eq!(s.history.undo.len(), steps + 1, "one undo step");
    assert_eq!((r["width"].as_u64(), r["height"].as_u64()), (Some(3840), Some(2160)));
    assert_eq!(r["footage"].as_array().unwrap().len(), 2, "{r}");
    for item in [clip, nested] {
        assert!(chain(&s, item).iter().all(|st| !matches!(st, FrameProcess::Upscale { .. })), "the effect replaces the footage step");
    }
    let model = effectcraft_effects::ai_upscale::popup_index_of("compact");
    assert_eq!(leading_upscale(&s, cid, cl), Some((model, 0, 0)));
    assert!(close(v3(&s.project, cid, cl, "transform/scale"), [200.0; 3]), "footage layers at 200 % show the 2× frame 1:1");
    assert!(close(v3(&s.project, cid, pl, "transform/scale"), [100.0; 3]), "recursive by default");
    assert_eq!(s.project.comp(inner).unwrap().width, 1600);
    s.execute("edit.undo", json!({})).unwrap();
    assert_eq!(chain(&s, clip).len(), 1);
    assert_eq!(s.project.comp(cid).unwrap().width, 1920);
    // Without AI, another model, a 4× factor (a comp scaled more than 2×).
    s.execute("comp.upscale", json!({"ai": false, "width": 1920})).unwrap();
    assert_eq!(chain(&s, clip).len(), 1);
    s.execute("edit.undo", json!({})).unwrap();
    let r = s.execute("comp.upscale", json!({"factor": 3, "recursive": false})).unwrap();
    assert_eq!(r["footage"].as_array().unwrap().len(), 1, "only footage the scaled comps show");
    assert!(chain(&s, clip).iter().all(|st| !matches!(st, FrameProcess::Upscale { .. })));
    assert_eq!(leading_upscale(&s, cid, cl).map(|u| u.1), Some(1), "a comp factor past 2× is Scale 4×");
    assert!(s.execute("comp.upscale", json!({"model": "nope"})).is_err());
}

/// Classic (no AI) is an upscaler every command takes: Upscale Composition, the AI
/// Processing chain, Composition AI's model and the Render Queue's AI upscale output; an unknown
/// name is still refused, and the refusal lists Classic.
#[test]
fn every_upscaler_command_takes_classic() {
    let (mut s, cid, _, _, _) = with_precomp(false);
    let clip = footage(&mut s, "clip", 640, 360);
    add(&mut s, cid, "clip", LayerSource::Footage { item: clip }, (640, 360), |_| {});
    s.execute("comp.upscale", json!({"model": "classic"})).unwrap();
    let lid = s.project.comp(cid).unwrap().layers.iter().find(|l| l.source.item() == Some(clip)).unwrap().id;
    assert!(chain(&s, clip).iter().all(|st| !matches!(st, FrameProcess::Upscale { .. })));
    assert_eq!(leading_upscale(&s, cid, lid).map(|u| u.0), Some(effectcraft_effects::ai_upscale::popup_index_of("classic")));
    let e = s.execute("comp.upscale", json!({"model": "nope"})).unwrap_err().to_string();
    assert!(e.contains("classic"), "{e}");
    let c = json!([{"kind": "upscale", "model": "classic", "factor": 4}]);
    let r = s.execute("footage.setAiProcessing", json!({"item": clip.0, "chain": c})).unwrap();
    assert_eq!(r["deprecated"], json!(true));
    assert!(chain(&s, clip).iter().all(|st| !matches!(st, FrameProcess::Upscale { .. })), "an upscale step is not stored");
    s.execute("comp.aiOptions", json!({"comp": cid.0, "upscale": "render", "upscaleModel": "classic"})).unwrap();
    assert_eq!(s.project.comp(cid).unwrap().ai.as_ref().map(|a| a.upscale_model.as_str()), Some("classic"));
    let r = s.execute("renderQueue.add", json!({"comp": cid.0, "format": "png", "output": "out/f_[#####].png", "aiUpscale": "classic"})).unwrap();
    assert!(r["width"].as_u64().is_some(), "{r}");
    assert!(s.project.render_queue.iter().any(|q| q.settings.ai_upscale.as_ref().is_some_and(|u| u.model == "classic")));
    assert!(s.execute("renderQueue.add", json!({"comp": cid.0, "format": "png", "output": "out/g_[#####].png", "aiUpscale": "nope"})).is_err());
}

/// Render Settings ▸ AI upscale output through `renderQueue.add` / `setRenderSettings`: the
/// model and factor, the reported size, off again, bad values refused; saved projects note it
/// (upstream drops it).
#[test]
fn render_queue_ai_upscale_output_settings() {
    let (mut s, _cid) = session(1920, 1080);
    let r = s.execute("renderQueue.add", json!({"format": "png", "output": "out/f_[#####].png", "aiUpscale": "compact"})).unwrap();
    assert_eq!((r["width"].as_u64(), r["height"].as_u64()), (Some(3840), Some(2160)));
    let it = &s.project.render_queue[0];
    assert_eq!(it.settings.ai_upscale, Some(effectcraft_project::render_queue::OutputUpscale { model: "compact".into(), factor: 2 }));
    // comp.new makes a sequence, which upstream opens as a plain comp.
    assert_eq!(effectcraft_engine::fork_compat::features(&s.project).1, ["Edit mode sequences", "Render Settings ▸ AI upscale output"]);
    s.execute("renderQueue.setRenderSettings", json!({"index": 1, "aiUpscaleFactor": 4})).unwrap();
    assert_eq!(s.project.render_queue[0].settings.ai_upscale.as_ref().map(|u| u.factor), Some(4));
    assert!(s.execute("renderQueue.setRenderSettings", json!({"index": 1, "aiUpscale": "nope"})).is_err());
    assert!(s.execute("renderQueue.setRenderSettings", json!({"index": 1, "aiUpscaleFactor": 3})).is_err());
    s.execute("renderQueue.setRenderSettings", json!({"index": 1, "aiUpscale": "off"})).unwrap();
    assert!(s.project.render_queue[0].settings.ai_upscale.is_none());
    // Saved without it: the file has no such key.
    assert!(!serde_json::to_string(&s.project.render_queue[0].settings).unwrap().to_lowercase().contains("upscale"));
}

/// An adjustment layer's effects work on the comp below in comp pixels: their pixel sizes and
/// points grow with the comp (points move with the content); a normal layer's stay (layer space).
#[test]
fn comp_scale_adjustment_layer_effects_follow_the_comp() {
    let (mut s, cid) = session(1440, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let adj = add(&mut s, cid, "adj", LayerSource::Solid { item: red }, (1440, 1080), |l| l.switches.adjustment = true);
    let normal = add(&mut s, cid, "normal", LayerSource::Solid { item: red }, (100, 100), |_| {});
    for l in [adj, normal] {
        s.execute("layer.select", json!({"layers": [l.0]})).unwrap();
        s.execute("effect.apply", json!({"effect": "ec.blur.ccradialfast"})).unwrap();
        s.execute("effect.apply", json!({"effect": "ec.blur.gaussian"})).unwrap();
    }
    let fx = |s: &Session, l: LayerId| -> Vec<(String, KValue)> {
        let mut v = vec![];
        s.project.comp(cid).unwrap().layer(l).unwrap().props.sub("effects").unwrap().walk("", &mut |path, p| {
            if matches!(p.ui, effectcraft_project::ParamUi::Point | effectcraft_project::ParamUi::Pixels) {
                v.push((path.to_string(), p.value.clone()));
            }
        });
        v
    };
    let (a0, n0) = (fx(&s, adj), fx(&s, normal));
    assert!(a0.iter().any(|(_, v)| matches!(v, KValue::Vec2(_))), "{a0:?}");
    s.execute("comp.scaleLayers", json!({"width": 3840, "height": 2160})).unwrap();
    assert_eq!(fx(&s, normal), n0, "layer space");
    for ((path, before), (_, after)) in a0.iter().zip(fx(&s, adj)) {
        match (before, &after) {
            (KValue::Vec2(b), KValue::Vec2(a)) => assert_eq!(*a, [b[0] * 2.0 + 480.0, b[1] * 2.0], "{path}"),
            (KValue::Scalar(b), KValue::Scalar(a)) => assert_eq!(*a, b * 2.0, "{path}"),
            other => panic!("{path}: {other:?}"),
        }
    }
}

/// World (comp-space) position of layer-space point `pt` of layer `l` at time 0.
fn world(p: &Project, cid: ItemId, l: LayerId, pt: [f64; 3]) -> [f64; 3] {
    let comp = p.comp(cid).unwrap();
    let ctx = effectcraft_render::EvalCtx::new(p, cid, comp, Tick::ZERO);
    let v = ctx.world_matrix(comp.layer(l).unwrap()).apply(effectcraft_geom::Vec3::from(pt));
    [v.x, v.y, v.z]
}

/// Cameras and lights have no Scale to carry the comp's growth: a layer
/// parented to one (a HUD on a camera) gets the unparented treatment (Position and Scale × the
/// factor, no offset), so it lands where the old scene, enlarged and centred, had it. A camera
/// parented to a null is carried by the null's Scale like any child.
#[test]
fn comp_scale_children_of_cameras_and_lights() {
    let (mut s, cid) = session(1440, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let null = add(&mut s, cid, "null", LayerSource::Null, (100, 100), |l| {
        l.switches.three_d = true;
        set3(l, "transform/position", [300.0, 200.0, 50.0]);
        set3(l, "transform/scale", [150.0, 150.0, 150.0]);
    });
    let cam = add(&mut s, cid, "cam", LayerSource::Camera, (0, 0), |l| set3(l, "transform/position", [700.0, 500.0, -900.0]));
    let cam2 = add(&mut s, cid, "cam2", LayerSource::Camera, (0, 0), |l| {
        l.parent = Some(null);
        set3(l, "transform/position", [10.0, 20.0, -500.0]);
    });
    let light = add(&mut s, cid, "light", LayerSource::Light { kind: LightKind::Point }, (0, 0), |l| set3(l, "transform/position", [200.0, 100.0, -300.0]));
    let kids: Vec<LayerId> = [cam, cam2, light]
        .into_iter()
        .map(|par| {
            add(&mut s, cid, "kid", LayerSource::Solid { item: red }, (100, 100), |l| {
                l.parent = Some(par);
                l.switches.three_d = true;
                set3(l, "transform/position", [40.0, -30.0, 600.0]);
                set3(l, "transform/scale", [80.0, 80.0, 80.0]);
                l.props.prop_mut("transform/rotationY").unwrap().value = KValue::Scalar(30.0);
            })
        })
        .collect();
    let before = s.project.clone();
    s.execute("comp.scaleLayers", json!({"width": 3840, "height": 2160})).unwrap();
    for k in kids {
        for pt in [[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [50.0, 50.0, 0.0]] {
            let (b, a) = (world(&before, cid, k, pt), world(&s.project, cid, k, pt));
            let want = [b[0] * 2.0 + 480.0, b[1] * 2.0, b[2] * 2.0];
            assert!(a.iter().zip(want).all(|(x, y)| (x - y).abs() < 1e-6), "layer {k:?} point {pt:?}: {a:?}, want {want:?}");
        }
    }
}

/// The first Point parameter of `l`'s effects, in layer space (effect space + the bounds' corner).
fn effect_point(s: &Session, cid: ItemId, l: LayerId) -> [f64; 2] {
    let comp = s.project.comp(cid).unwrap();
    let layer = comp.layer(l).unwrap();
    let o = effectcraft_render::effect_bounds(&s.project, comp, layer).1;
    let mut v = None;
    layer.props.sub("effects").unwrap().walk("", &mut |_, p| {
        if let (effectcraft_project::ParamUi::Point, KValue::Vec2(x)) = (&p.ui, &p.value) {
            v.get_or_insert([x[0] + o[0], x[1] + o[1]]);
        }
    });
    v.unwrap()
}

/// A text or shape layer's effect space is a comp-sized rectangle centred on
/// the layer, so its corner moves when the comp grows: the effect points move with it and stay on
/// the content (in layer space, which the layer's Scale carries).
#[test]
fn comp_scale_text_and_shape_effect_points_stay_on_the_content() {
    let (mut s, cid) = session(1440, 1080);
    let shape =
        s.execute("layer.newShape", json!({"kind": "rect", "size": [100, 100], "position": [300, 200]})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    let text = s.execute("layer.newText", json!({"text": "Hi", "position": [600, 500], "size": 40})).unwrap()["layer"].as_u64().map(LayerId).unwrap();
    for l in [shape, text] {
        s.execute("layer.select", json!({"layers": [l.0]})).unwrap();
        s.execute("effect.apply", json!({"effect": "ec.blur.radial"})).unwrap();
    }
    let before = [effect_point(&s, cid, shape), effect_point(&s, cid, text)];
    s.execute("comp.scaleLayers", json!({"width": 3840, "height": 2160})).unwrap();
    assert_eq!([effect_point(&s, cid, shape), effect_point(&s, cid, text)], before);
}

fn effect_param(s: &Session, cid: ItemId, l: LayerId, id: &str) -> Vec<f64> {
    let mut v = vec![];
    s.project.comp(cid).unwrap().layer(l).unwrap().props.sub("effects").unwrap().walk("", &mut |_, p| {
        if p.match_id == id {
            v.push(p.value.as_f64());
        }
    });
    v
}

fn set_effect_param(s: &mut Session, cid: ItemId, id: &str, v: f64) {
    s.edit("set", None, |p, _| {
        for l in &mut p.comp_mut(cid).unwrap().layers {
            if let Some(fx) = l.props.sub_mut("effects") {
                fx.walk_mut(&mut |p| {
                    if p.match_id == id {
                        p.value = KValue::Scalar(v);
                    }
                });
            }
        }
        Ok(())
    })
    .unwrap();
}

/// A precomp layer whose source was scaled: its layer styles' pixel measures
/// (Drop Shadow Distance and Size) and its blur radius follow its larger layer space.
#[test]
fn comp_scale_precomp_layer_styles_and_blur_follow_its_layer_space() {
    let (mut s, cid, _inner, pl, _) = with_precomp(false);
    s.execute("layer.style.dropShadow", json!({"layers": [pl.0]})).unwrap();
    s.execute("layer.select", json!({"layers": [pl.0]})).unwrap();
    s.execute("effect.apply", json!({"effect": "ec.blur.gaussian"})).unwrap();
    set_effect_param(&mut s, cid, "blurriness", 8.0);
    let get = |s: &Session, path: &str| scalar(&s.project, cid, pl, path);
    let (dist, size) = (get(&s, "layerStyles/dropShadow/distance"), get(&s, "layerStyles/dropShadow/size"));
    s.execute("comp.scaleLayers", json!({"factor": 2, "recursive": true})).unwrap();
    assert_eq!(get(&s, "layerStyles/dropShadow/distance"), dist * 2.0);
    assert_eq!(get(&s, "layerStyles/dropShadow/size"), size * 2.0);
    assert_eq!(effect_param(&s, cid, pl, "blurriness"), [16.0]);
}

/// An adjustment layer's blur and glow radii grow with the comp (effect
/// parameters carry no unit: the common pixel-size parameters are listed); a normal layer's stay.
#[test]
fn comp_scale_adjustment_layer_blur_radius_follows_the_comp() {
    let (mut s, cid) = session(1920, 1080);
    let red = solid(&mut s, 100, 100, [1.0, 0.0, 0.0]);
    let adj = add(&mut s, cid, "adj", LayerSource::Solid { item: red }, (1920, 1080), |l| l.switches.adjustment = true);
    let normal = add(&mut s, cid, "normal", LayerSource::Solid { item: red }, (100, 100), |_| {});
    for l in [adj, normal] {
        s.execute("layer.select", json!({"layers": [l.0]})).unwrap();
        s.execute("effect.apply", json!({"effect": "ec.blur.gaussian"})).unwrap();
        s.execute("effect.apply", json!({"effect": "ec.stylize.glow"})).unwrap();
    }
    set_effect_param(&mut s, cid, "blurriness", 6.0);
    let sizes = |s: &Session, l: LayerId| [effect_param(s, cid, l, "blurriness"), effect_param(s, cid, l, "radius")].concat();
    let (a0, n0) = (sizes(&s, adj), sizes(&s, normal));
    assert_eq!(a0.len(), 2);
    s.execute("comp.scaleLayers", json!({"factor": 2})).unwrap();
    assert_eq!(sizes(&s, adj), a0.iter().map(|v| v * 2.0).collect::<Vec<_>>());
    assert_eq!(sizes(&s, normal), n0);
}

/// The listed pixel-size parameters exist (a parameter renamed upstream would
/// silently stop being scaled).
#[test]
fn comp_scale_pixel_size_parameters_exist() {
    for (effect, param) in effectcraft_engine::commands::comp_scale::PIXEL_SIZES {
        let spec = effectcraft_effects::find(effect).unwrap_or_else(|| panic!("{effect}"));
        let p = spec.params.iter().find(|p| p.id == *param).unwrap_or_else(|| panic!("{effect} {param}"));
        assert!(matches!(p.ui, effectcraft_project::ParamUi::Slider { .. }), "{effect} {param}");
    }
}

/// `comp.upscale` without `model` uses the installed default upscaler, and Classic
/// when none is installed (it never schedules a step that can't run).
#[test]
fn comp_upscale_without_a_model_uses_the_installed_default() {
    let _turn = AUTO_TURN.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    for (installed, want) in [(Some("liveaction_span"), "liveaction_span"), (None, "classic")] {
        let (mut s, cid, _, _, _) = with_precomp(false);
        let clip = footage(&mut s, "clip", 1920, 1080);
        add(&mut s, cid, "clip", LayerSource::Footage { item: clip }, (1920, 1080), |_| {});
        with_auto(AutoUpscaler(installed), || s.execute("comp.upscale", json!({})).unwrap());
        let lid = s.project.comp(cid).unwrap().layers.iter().find(|l| l.source.item() == Some(clip)).unwrap().id;
        assert_eq!(leading_upscale(&s, cid, lid).map(|u| u.0), Some(effectcraft_effects::ai_upscale::popup_index_of(want)), "{want}");
    }
}

#[test]
fn comp_upscale_skips_adjustment_layers_and_always_marks_deprecated() {
    let (mut s, cid, _, _, _) = with_precomp(false);
    let clip = footage(&mut s, "clip", 640, 360);
    let adj = add(&mut s, cid, "adj", LayerSource::Footage { item: clip }, (640, 360), |l| l.switches.adjustment = true);
    let r = s.execute("comp.upscale", json!({"ai": false, "factor": 2})).unwrap();
    assert_eq!(r["deprecated"], json!(true));
    assert_eq!(r["instead"], json!(["comp.scaleLayers"]));
    let r = s.execute("comp.upscale", json!({"ai": true, "model": "classic", "factor": 1})).unwrap();
    assert_eq!(r["deprecated"], json!(true));
    assert!(leading_upscale(&s, cid, adj).is_none(), "adjustment layers must not get AI Upscale");
}

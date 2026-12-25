//! Pin Field 3D's Use Comp Camera through the renderer: the comp's camera layer
//! moves the field, and the layer cache notices the camera moving (`READS_COMP_SCENE`).

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use effectcraft_color::Label;
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, LayerSource, Project, Solid};
use effectcraft_time::{FrameRate, Tick};

/// A black 200 × 100 2D solid with Pin Field (white points, Use Comp Camera), under a camera
/// layer panned right by `pan` px (`None`: no camera layer).
fn scene(pan: Option<f64>) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let comp = Comp::new(200, 100, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [0.0; 3], width: 200, height: 100, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (200, 100), None);
    let pf = effectcraft_effects::pinfield::ID;
    let spec = effectcraft_effects::find(pf).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [200.0, 100.0]);
    p.next_id = next;
    for (k, v) in [
        ("mode", Value::Enum(effectcraft_effects::pinfield::MODE_POINTS)),
        ("pointSize", Value::Scalar(6.0)),
        ("colour", Value::Enum(effectcraft_effects::pinfield::COLOUR_SOLID)),
        ("columns", Value::Scalar(8.0)),
        ("rows", Value::Scalar(4.0)),
        ("depthFade", Value::Scalar(0.0)),
        ("useCompCamera", Value::Bool(true)),
    ] {
        g.prop_mut(k).unwrap().value = v;
    }
    l.props.sub_mut("effects").unwrap().children.push(g.into());
    let mut layers = vec![l];
    if let Some(pan) = pan {
        let mut cam = build::layer(&mut p, &comp, "Camera", LayerSource::Camera, (200, 100), None);
        for path in ["transform/position", "transform/poi"] {
            let pr = cam.props.prop_mut(path).unwrap();
            let Value::Vec3(v) = pr.value else { panic!("{path}: {:?}", pr.value) };
            pr.value = Value::Vec3([v[0] + pan, v[1], v[2]]);
        }
        layers.insert(0, cam);
    }
    p.comp_mut(cid).unwrap().layers = layers.into();
    (p, cid)
}

fn render(scene: &(Project, ItemId), cache: Option<&crate::LayerCache>) -> crate::Image {
    let mut r = crate::Renderer::new(&scene.0, &crate::NoFootage, crate::RenderOpts::default());
    r.cache = cache;
    r.comp_frame(scene.1, Tick::ZERO)
}

/// The alpha-weighted centre (x) of the points.
fn centre_x(img: &crate::Image) -> f32 {
    let (mut m, mut sx) = (0.0, 0.0);
    for y in 0..img.height {
        for x in 0..img.width {
            let a = img.get(x as i64, y as i64)[0];
            m += a;
            sx += a * x as f32;
        }
    }
    assert!(m > 1.0, "points drawn");
    sx / m
}

#[test]
fn moving_the_comp_camera_rekeys_and_moves_the_field() {
    let cache = crate::LayerCache::default();
    let (here, panned) = (scene(Some(0.0)), scene(Some(40.0)));
    let a = render(&here, Some(&cache));
    let b = render(&panned, Some(&cache));
    assert_eq!(b.data, render(&panned, None).data, "the cached render after the camera moved");
    let (xa, xb) = (centre_x(&a), centre_x(&b));
    // The left columns leave the frame, so the centre moves less than the pan.
    assert!(xb < xa - 8.0, "panning the camera right moves the field left: {xa} -> {xb}");
    // No camera layer: the orbit camera (the default view's field is not the camera's).
    let orbit = render(&scene(None), None);
    assert_ne!(orbit.data, a.data);
}

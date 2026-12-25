//! The moved Scale Composition maths.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::sync::Arc;

use effectcraft_color::Label;
use effectcraft_comp_tools::scale::*;
use effectcraft_keyframe::Value as KValue;
use effectcraft_project::{Comp, Footage, FootageKind, ItemId, ItemKind, LayerId, LayerSource, Project, build};
use effectcraft_time::{FrameRate, Tick};

#[test]
fn comp_scale_factor_and_centring() {
    assert_eq!(factor_for((1920, 1080), (3840, 2160), Fit::Contain), (2.0, [0.0, 0.0]));
    // Another aspect: one factor (the old frame fits), centred.
    assert_eq!(factor_for((1440, 1080), (3840, 2160), Fit::Contain), (2.0, [480.0, 0.0]));
    let (c, off) = factor_for((1440, 1080), (3840, 2160), Fit::Cover);
    assert!((c - 3840.0 / 1440.0).abs() < 1e-12 && off[0].abs() < 1e-9 && (off[1] - (2160.0 - 1080.0 * c) / 2.0).abs() < 1e-9);
}

#[test]
fn the_ai_factor_is_2_up_to_a_2x_comp_then_4() {
    assert_eq!(ai_factor_for(1.0), 2);
    assert_eq!(ai_factor_for(2.0), 2);
    assert_eq!(ai_factor_for(2.0 + 1e-9), 2, "rounding noise");
    assert_eq!(ai_factor_for(2.1), 4);
    assert_eq!(ai_factor_for(8.0), 4);
}

/// A 1920×1080 comp with a null "Parent" (position keyed nowhere) and a null "Child" under it.
fn scene() -> (Project, ItemId, LayerId, LayerId) {
    let mut proj = Project::default();
    let mut comp = Comp::new(1920, 1080, FrameRate::FPS_24, Tick::from_seconds_f64(1.0));
    let mut parent = build::layer(&mut proj, &comp, "Parent", LayerSource::Null, (100, 100), None);
    parent.props.prop_mut("transform/position").unwrap().value = KValue::Vec3([100.0, 50.0, 0.0]);
    let mut child = build::layer(&mut proj, &comp, "Child", LayerSource::Null, (100, 100), None);
    child.parent = Some(parent.id);
    child.props.prop_mut("transform/position").unwrap().value = KValue::Vec3([10.0, 20.0, 0.0]);
    let (pid, cid_l) = (parent.id, child.id);
    comp.layers = vec![child, parent].into();
    let cid = proj.add_item("Main", Label::None, None, ItemKind::Comp(Arc::new(comp)));
    (proj, cid, pid, cid_l)
}

fn v3(p: &Project, cid: ItemId, l: LayerId, path: &str) -> [f64; 3] {
    match &p.comp(cid).unwrap().layer(l).unwrap().props.prop(path).unwrap().value {
        KValue::Vec3(v) => *v,
        KValue::Vec2(v) => [v[0], v[1], 0.0],
        other => panic!("{other:?}"),
    }
}

#[test]
fn scale_comp_scales_unparented_layers_and_leaves_their_children_alone() {
    let (mut p, cid, parent, child) = scene();
    let (anchor, scale) = (v3(&p, cid, parent, "transform/anchor"), v3(&p, cid, parent, "transform/scale"));
    let r = scale_comp(&mut p, cid, (3840, 2160), Fit::Contain, false).unwrap();
    assert_eq!((r.factor, r.width, r.height, r.comps.clone()), (2.0, 3840, 2160, vec![cid]));
    let c = p.comp(cid).unwrap();
    assert_eq!((c.width, c.height), (3840, 2160));
    assert_eq!(v3(&p, cid, parent, "transform/position")[..2], [200.0, 100.0]);
    assert_eq!(v3(&p, cid, parent, "transform/scale")[0], scale[0] * 2.0);
    assert_eq!(v3(&p, cid, parent, "transform/anchor"), anchor, "layer space stays");
    assert_eq!(v3(&p, cid, child, "transform/position")[..2], [10.0, 20.0], "the parent's scale carries the child");
    assert_eq!(v3(&p, cid, child, "transform/scale")[0], 100.0);
}

#[test]
fn another_aspect_centres_the_content_by_the_margin() {
    let (mut p, cid, parent, _) = scene();
    let r = scale_comp(&mut p, cid, (2880, 1080), Fit::Contain, false).unwrap();
    assert_eq!(r.factor, 1.0);
    assert_eq!(v3(&p, cid, parent, "transform/position")[..2], [100.0 + 480.0, 50.0]);
}

#[test]
fn scale_comp_refuses_a_missing_comp_and_changes_nothing() {
    let (mut p, cid, _, _) = scene();
    let before = p.clone();
    assert_eq!(scale_comp(&mut p, ItemId(9999), (10, 10), Fit::Contain, false), Err(ScaleError::NoComp));
    assert_eq!(p, before);
    let _ = cid;
}

#[test]
fn a_new_size_is_clamped_to_the_supported_range() {
    let (mut p, cid, _, _) = scene();
    let r = scale_comp(&mut p, cid, (1, 100_000), Fit::Cover, false).unwrap();
    assert_eq!((r.width, r.height), (4, 30_000));
}

fn video(p: &mut Project, name: &str, edit: impl FnOnce(&mut Footage)) -> ItemId {
    let mut f = Footage { kind: FootageKind::Video, has_video: true, width: 16, height: 9, ..Default::default() };
    edit(&mut f);
    p.add_item(name, Label::None, None, ItemKind::Footage(f))
}

#[test]
fn an_upscale_touches_each_pixel_footage_once() {
    let mut proj = Project::default();
    let mut comp = Comp::new(16, 9, FrameRate::FPS_24, Tick::from_seconds_f64(1.0));
    let clip = video(&mut proj, "clip", |_| {});
    let still = video(&mut proj, "still", |f| f.kind = FootageKind::Still);
    let svg = video(&mut proj, "logo", |f| f.codec = "SVG".into());
    let depth = video(&mut proj, "depth", |f| {
        f.kind = FootageKind::Sequence;
        f.depth_bake = Some(effectcraft_project::DepthBake {
            comp: ItemId(1),
            layer: LayerId(1),
            model: "m".into(),
            normalise: "percentile".into(),
            bits: 16,
            range: "entire".into(),
            fingerprint: String::new(),
            steady: None,
            steady_strength: None,
            size: None,
        });
    });
    let audio = video(&mut proj, "audio", |f| {
        f.kind = FootageKind::Audio;
        f.has_video = false;
    });
    let mut layers = vec![];
    for (name, item) in [("a", clip), ("b", clip), ("c", still), ("d", svg), ("e", depth), ("f", audio)] {
        layers.push(build::layer(&mut proj, &comp, name, LayerSource::Footage { item }, (16, 9), None));
    }
    comp.layers = layers.into();
    let cid = proj.add_item("Main", Label::None, None, ItemKind::Comp(Arc::new(comp)));
    assert_eq!(footage_in(&proj, &[cid]), [clip, still], "each once, in layer order; no vector, depth map or audio");
    assert!(footage_in(&proj, &[ItemId(4242)]).is_empty());
}

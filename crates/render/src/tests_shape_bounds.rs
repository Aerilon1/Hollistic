//! Effects that measure from the layer bounds (centre, edges, corners, tiles) treat a
//! centred shape layer like a comp-sized solid with the same picture. A shape layer's bounds are
//! comp-sized and centred on its origin; effects work in effect space, measured from the
//! bounds' top-left (upstream #227, which replaced the custom `pin_rect` fix).

use effectcraft_color::Label;
use effectcraft_keyframe::{ShapePath, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, ItemKind, LayerSource, MaskMode, Project, Solid};
use effectcraft_time::{FrameRate, Tick};

use crate::{Image, render_frame};

const W: u32 = 200;
const H: u32 = 100;

/// Comp-sized `shape` layer (a centred 180×80 red rectangle) or a comp-sized red solid with the
/// same rectangle as a mask, with effect `id` set to `vals` (points in effect space, the same on
/// both layers).
fn render(shape: bool, id: &str, vals: &[(&str, Value)]) -> Image {
    let mut p = Project::default();
    p.settings.bit_depth = effectcraft_project::BitDepth::Bpc32;
    let comp = Comp::new(W, H, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let mut l = if shape {
        let mut l = build::layer(&mut p, &comp, "Shape", LayerSource::Shape, (W, H), None);
        let mut next = p.next_id;
        let mut ids = Ids(&mut next);
        let rect = build::shape_rect(&mut ids, [W as f64, H as f64], [0.0, 0.0], 0.0);
        let fill = build::shape_fill(&mut ids, [1.0, 0.0, 0.0, 1.0]);
        let g = build::shape_group(&mut ids, "Rectangle 1", vec![rect, fill]);
        p.next_id = next;
        if let Some(c) = l.props.sub_mut("contents") {
            c.children.push(g.into());
        }
        l
    } else {
        let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: W, height: H, pixel_aspect: 1.0 }));
        let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (W, H), None);
        let mut next = p.next_id;
        let m = build::mask(&mut Ids(&mut next), "Mask 1", ShapePath::rect([100.0, 50.0], W as f64, H as f64), MaskMode::Add, [255, 255, 0]);
        p.next_id = next;
        if let Some(c) = l.props.sub_mut("masks") {
            c.children.push(m.into());
        }
        l
    };
    let Some(spec) = effectcraft_effects::find(id) else { return Image::new(1, 1) };
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [W as f64, H as f64]);
    p.next_id = next;
    // The same random seed (the effect's uid) on both layers.
    g.uid = 999_999;
    for (k, v) in vals {
        if let Some(pr) = g.prop_mut(k) {
            pr.value = v.clone();
        }
    }
    if let Some(e) = l.props.sub_mut("effects") {
        e.children.push(g.into());
    }
    if let Some(c) = p.comp_mut(cid) {
        c.layers.push(l);
    }
    render_frame(&p, cid, Tick::from_seconds_f64(0.5), 1.0)
}

fn max_diff(a: &Image, b: &Image) -> f32 {
    if (a.width, a.height) != (b.width, b.height) {
        return f32::INFINITY;
    }
    a.data.iter().zip(&b.data).map(|(p, q)| (0..4).map(|i| (p[i] - q[i]).abs()).fold(0.0, f32::max)).fold(0.0, f32::max)
}

/// Every registered effect at its defaults: which ones see a centred shape layer differently
/// from the equivalent solid. Run with `--ignored --nocapture` to list them.
#[test]
#[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
fn sweep_effects_on_a_centred_shape_layer() {
    let mut differ = vec![];
    for spec in effectcraft_effects::registry() {
        let d = max_diff(&render(true, spec.id, &[]), &render(false, spec.id, &[]));
        if d > 0.02 {
            differ.push(format!("{} ({d:.3})", spec.id));
        }
    }
    println!("{} effects differ:\n{}", differ.len(), differ.join("\n"));
}

/// Effects that measure from the layer bounds (Lens Flare's axis, Lumetri's vignette, CC Tiler
/// and Griddler tiles, Bevel Edges, Cylinder / Sphere textures, Card Wipe cards, Repetile,
/// Basic 3D, Optics Compensation, Pixel Polly, Caustics, Radio Waves' reflection) render a
/// centred shape layer like the equivalent solid. Before, they measured from a rectangle at the
/// shape layer's origin: Bevel Edges bevelled one quadrant, Card Wipe showed a corner.
#[test]
fn bounds_effects_see_all_of_a_centred_shape_layer() {
    let n = Value::Scalar;
    let cases: &[(&str, Vec<(&str, Value)>)] = &[
        ("ec.distort.cctiler", vec![]),
        ("ec.distort.ccgriddler", vec![("tileSize", n(20.0)), ("cutTiles", Value::Bool(true))]),
        ("ec.distort.opticscompensation", vec![("fieldOfView", n(60.0))]),
        ("ec.color.lumetri", vec![("vignette/vignetteAmount", n(-3.0))]),
        ("ec.generate.lensflare", vec![]),
        ("ec.perspective.beveledges", vec![]),
        ("ec.perspective.cccylinder", vec![]),
        ("ec.perspective.ccsphere", vec![]),
        ("ec.stylize.ccrepetile", vec![("expandRight", n(20.0)), ("expandUp", n(10.0))]),
        ("ec.transition.cardwipe", vec![]),
        ("ec.sim.ccpixelpolly", vec![]),
        ("ec.generate.radiowaves", vec![("waveMotion/reflection", Value::Bool(true))]),
    ];
    let mut bad = vec![];
    for (id, vals) in cases {
        let d = max_diff(&render(true, id, vals), &render(false, id, vals));
        if d > 0.05 {
            bad.push(format!("{id}: {d:.3}"));
        }
    }
    assert!(bad.is_empty(), "differ on a shape layer: {bad:?}");
}

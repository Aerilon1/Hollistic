//! Effects that measure from the layer bounds agree with the CPU on a shape layer,
//! whose comp-sized bounds are centred on its origin (effect space).

use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{BitDepth, LayerSource};
use effectcraft_time::Tick;

use crate::tests::{Scene, check, compare_at, n, opts};

#[test]
fn bounds_effects_on_a_shape_layer() {
    let on = || Value::Bool(true);
    let cases: [(&str, &[(&str, Value)]); 11] = [
        ("ec.distort.cctiler", &[]),
        ("ec.distort.ccgriddler", &[("cutTiles", on()), ("tileSize", n(17.0))]),
        ("ec.distort.opticscompensation", &[("fieldOfView", n(60.0))]),
        ("ec.distort.magnify", &[("size", n(15.0)), ("resizeLayer", on())]),
        ("ec.color.lumetri", &[("vignette/vignetteAmount", n(-3.0))]),
        ("ec.generate.lensflare", &[]),
        ("ec.perspective.beveledges", &[("edgeThickness", n(0.1)), ("lightIntensity", n(0.5))]),
        ("ec.perspective.cccylinder", &[("rotation", n(30.0))]),
        ("ec.perspective.ccsphere", &[("radius", n(18.0)), ("rotationY", n(35.0))]),
        ("ec.stylize.ccrepetile", &[("expandRight", n(10.0)), ("expandUp", n(4.0))]),
        ("ec.transition.cardwipe", &[("completion", n(40.0))]),
    ];
    for (id, vals) in cases {
        let mut s = Scene::new(BitDepth::Bpc32);
        let mut l = build::layer(&mut s.p, &s.comp, "Shape", LayerSource::Shape, (97, 61), None);
        let mut next = s.p.next_id;
        let mut ids = Ids(&mut next);
        let rect = build::shape_rect(&mut ids, [90.0, 54.0], [0.0, 0.0], 0.0);
        let fill = build::shape_fill(&mut ids, [0.9, 0.3, 0.1, 1.0]);
        let g = build::shape_group(&mut ids, "Rectangle 1", vec![rect, fill]);
        s.p.next_id = next;
        if let Some(c) = l.props.sub_mut("contents") {
            c.children.push(g.into());
        }
        s.effect(&mut l, id, vals);
        s.push(l);
        check(&format!("{id} on a shape layer"), compare_at(&s, opts(), Tick::ZERO), 0.0);
    }
}

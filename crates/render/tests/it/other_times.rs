//! The layer cache and the effects that read their layer at other times: an
//! expression evaluated at the frame time only can't key them (9030-03), and a temporal AI Upscale
//! keys by the layer time (9030-02).
#![allow(clippy::expect_used)] // Test setup.

use effectcraft_color::Label;
use effectcraft_keyframe::Value;
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, ItemId, ItemKind, Layer, LayerSource, Project, Solid};
use effectcraft_render::EvalCtx;
use effectcraft_render::cache::layer_key;
use effectcraft_time::{FrameRate, Tick};

fn setup() -> (Project, ItemId, Comp) {
    let mut p = Project::default();
    let comp = Comp::new(64, 48, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    (p, cid, comp)
}

fn solid(p: &mut Project, comp: &Comp, name: &str) -> Layer {
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [0.6, 0.4, 0.2], width: 64, height: 48, pixel_aspect: 1.0 }));
    build::layer(p, comp, name, LayerSource::Solid { item: sid }, (64, 48), None)
}

fn add_effect(p: &mut Project, l: &mut Layer, id: &str, vals: &[(&str, Value)]) {
    let spec = effectcraft_effects::find(id).expect("registered");
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [64.0, 48.0]);
    p.next_id = next;
    for (k, v) in vals {
        g.prop_mut(k).expect("param").value = v.clone();
    }
    l.props.sub_mut("effects").expect("effects").children.push(g.into());
}

/// The layer cache key of the comp's layer `index` at `t` seconds.
fn key(p: &Project, cid: ItemId, index: usize, t: f64) -> Option<u64> {
    let c = p.comp(cid).expect("comp");
    layer_key(&EvalCtx::new(p, cid, c, Tick::from_seconds_f64(t)), &c.layers[index], 1.0, false, false)
}

/// 9030-02 (consequence 2): a temporal AI Upscale (RealViformer) reads the frames of its chunk
/// before t, so one still input shown at two layer times gives two results: the key holds the
/// layer time. A single-frame model keys by the pixels only.
#[test]
fn a_temporal_ai_upscale_keys_the_layer_time() {
    use effectcraft_effects::ai_upscale::{ID, popup_index_of};
    let keys = |model: &str| {
        let (mut p, cid, comp) = setup();
        let mut l = solid(&mut p, &comp, "Plate");
        add_effect(&mut p, &mut l, ID, &[("model", Value::Enum(popup_index_of(model)))]);
        p.comp_mut(cid).expect("comp").layers.push(l);
        (key(&p, cid, 0, 0.5), key(&p, cid, 0, 1.0))
    };
    let (a, b) = keys("realviformer");
    assert!(a.is_some() && a != b, "temporal: {a:?} {b:?}");
    let (a, b) = keys("compact");
    assert!(a.is_some() && a == b, "single frame: {a:?} {b:?}");
}

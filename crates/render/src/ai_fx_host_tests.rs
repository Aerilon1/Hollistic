//! AI Upscale's Scale ▸ Auto in the renderer: the drawn scale over a layer's span
//! and the layer cache key.

use effectcraft_color::Label;
use effectcraft_geom::{Mat3, vec2};
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::build::{self, Ids};
use effectcraft_project::{Comp, ItemId, ItemKind, LayerSource, Project, Solid};
use effectcraft_time::{FrameRate, Tick};

use super::{computed_here, drawn_scale, fold_auto_scale};
use crate::{EvalCtx, NoFootage, RenderOpts, Renderer};

/// A 200 × 100 comp (30 fps, 2 s) with one 40 × 20 solid at Scale `scale` %.
fn setup(scale: f64) -> (Project, ItemId) {
    let mut p = Project::default();
    let comp = Comp::new(200, 100, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(comp.clone().into()));
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.5, 0.25], width: 40, height: 20, pixel_aspect: 1.0 }));
    let mut l = build::layer(&mut p, &comp, "Solid", LayerSource::Solid { item: sid }, (40, 20), None);
    set_scale(&mut l, scale);
    p.comp_mut(cid).unwrap().layers.push(l);
    (p, cid)
}

fn set_scale(l: &mut effectcraft_project::Layer, s: f64) {
    l.props.prop_mut("transform/scale").unwrap().value = Value::Vec3([s, s, 100.0]);
}

/// AI Upscale on layer `i` with Scale `scale` (an index; Auto = 2).
fn add_upscale(p: &mut Project, cid: ItemId, i: usize, scale: u32) {
    let spec = effectcraft_effects::find(effectcraft_effects::ai_upscale::ID).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [40.0, 20.0]);
    p.next_id = next;
    g.prop_mut("scale").unwrap().value = Value::Enum(scale);
    p.comp_mut(cid).unwrap().layers[i].props.sub_mut("effects").unwrap().children.push(g.into());
}

/// [`drawn_scale`] of layer `i` at comp frame `frame` with render scale `scale`.
fn drawn(p: &Project, cid: ItemId, i: usize, frame: i64, scale: f64) -> f64 {
    let r = Renderer::new(p, &NoFootage, RenderOpts { scale, ..RenderOpts::default() });
    let comp = p.comp(cid).unwrap();
    let ctx = EvalCtx::new(p, cid, comp, FrameRate::FPS_30.tick_of(frame));
    drawn_scale(&r, &ctx, &comp.layers[i])
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

/// A 200 % layer is drawn at 2 output pixels per layer pixel at Full, 1 at Half.
#[test]
fn drawn_scale_follows_the_layer_and_the_render_scale() {
    let (p, cid) = setup(200.0);
    assert!(close(drawn(&p, cid, 0, 0, 1.0), 2.0));
    assert!(close(drawn(&p, cid, 0, 0, 0.5), 1.0));
    // Non-uniform scale and rotation: the larger axis counts, rotation doesn't.
    let (mut p, cid) = setup(100.0);
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    l.props.prop_mut("transform/scale").unwrap().value = Value::Vec3([120.0, 250.0, 100.0]);
    l.props.prop_mut("transform/rotation").unwrap().value = Value::Scalar(33.0);
    assert!(close(drawn(&p, cid, 0, 0, 1.0), 2.5));
}

/// A layer zoomed 100 → 300 % over its span is drawn at 3 on every frame (the maximum over the
/// span: no 2× ↔ 4× flip in the middle of the move).
#[test]
fn a_zoom_takes_its_largest_scale_on_every_frame() {
    let (mut p, cid) = setup(100.0);
    let last = FrameRate::FPS_30.tick_of(59);
    p.comp_mut(cid).unwrap().layers[0].props.prop_mut("transform/scale").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Vec3([100.0, 100.0, 100.0])), Keyframe::new(last, Value::Vec3([300.0, 300.0, 100.0]))];
    for f in [0, 10, 30, 59] {
        assert!(close(drawn(&p, cid, 0, f, 1.0), 3.0), "frame {f}: {}", drawn(&p, cid, 0, f, 1.0));
    }
    // Only the layer's own span counts: trimmed before the zoom ends, it's drawn smaller.
    let l = &mut p.comp_mut(cid).unwrap().layers[0];
    l.out_point = FrameRate::FPS_30.tick_of(30);
    let d = drawn(&p, cid, 0, 0, 1.0);
    assert!(d > 1.9 && d < 2.1, "{d}");
}

/// A parented layer is drawn at its parent's scale times its own.
#[test]
fn a_parent_multiplies() {
    let (mut p, cid) = setup(200.0);
    let comp = p.comp(cid).unwrap().clone();
    let sid = p.add_item("Parent", Label::Red, None, ItemKind::Solid(Solid { color: [0.0; 3], width: 10, height: 10, pixel_aspect: 1.0 }));
    let mut parent = build::layer(&mut p, &comp, "Parent", LayerSource::Solid { item: sid }, (10, 10), None);
    set_scale(&mut parent, 150.0);
    let c = p.comp_mut(cid).unwrap();
    c.layers[0].parent = Some(parent.id);
    c.layers.push(parent);
    assert!(close(drawn(&p, cid, 0, 0, 1.0), 3.0));
}

/// A collapsed precomp's layers are drawn through its transform (`outer`): 150 % × 200 % = 3.
#[test]
fn a_collapsed_precomp_multiplies() {
    let (p, cid) = setup(200.0);
    let mut r = Renderer::new(&p, &NoFootage, RenderOpts::default());
    r.outer = Some(Mat3::translate(vec2(7.0, -3.0)) * Mat3::scale(vec2(1.5, 1.5)));
    let comp = p.comp(cid).unwrap();
    let ctx = EvalCtx::new(&p, cid, comp, Tick::ZERO);
    assert!(close(drawn_scale(&r, &ctx, &comp.layers[0]), 3.0));
}

/// A 3D layer: the projection's Jacobian at the layer's centre (the default camera draws the
/// z = 0 plane 1:1; nearer the camera is larger).
#[test]
fn a_3d_layer_uses_its_projection() {
    let (mut p, cid) = setup(200.0);
    p.comp_mut(cid).unwrap().layers[0].switches.three_d = true;
    let d = drawn(&p, cid, 0, 0, 1.0);
    assert!((d - 2.0).abs() < 1e-3, "{d}");
    let pos = p.comp_mut(cid).unwrap().layers[0].props.prop_mut("transform/position").unwrap();
    let v = pos.value.as_vec3();
    // 100 pixels nearer the camera (about 278 from the z = 0 plane in a 200-wide comp).
    pos.value = Value::Vec3([v[0], v[1], -100.0]);
    let near = drawn(&p, cid, 0, 0, 1.0);
    assert!(near > 2.1, "{near}");
}

/// A render job asks once: the second call with the same transforms is remembered; a changed
/// transform computes anew.
#[test]
fn repeated_calls_hit_the_memo() {
    // A scale no other test uses (the memo is process-wide).
    let (mut p, cid) = setup(237.0);
    let n0 = computed_here();
    let a = drawn(&p, cid, 0, 0, 1.0);
    assert_eq!(computed_here(), n0 + 1);
    let b = drawn(&p, cid, 0, 40, 1.0);
    assert_eq!(computed_here(), n0 + 1, "remembered (another frame of the same span)");
    assert_eq!(a, b);
    set_scale(&mut p.comp_mut(cid).unwrap().layers[0], 238.0);
    assert!(close(drawn(&p, cid, 0, 0, 1.0), 2.38));
    assert_eq!(computed_here(), n0 + 2);
    // An expression on the transform isn't remembered.
    let pos = p.comp_mut(cid).unwrap().layers[0].props.prop_mut("transform/rotation").unwrap();
    pos.expr = Some(effectcraft_project::Expression { text: "value".into(), enabled: true });
    let _ = drawn(&p, cid, 0, 0, 1.0);
    let _ = drawn(&p, cid, 0, 0, 1.0);
    assert_eq!(computed_here(), n0 + 4);
}

/// The layer cache key of a layer with AI Upscale ▸ Auto follows the need it makes in eighths:
/// 150 % and 300 % differ (2× resampled to 1.5, 4× resampled to 3); 151 % and 160 % make the
/// same 1.625 and share the key. Explicit 2× doesn't fold anything.
#[test]
fn the_layer_key_follows_the_auto_need() {
    // The keys fold the installed restorer's fingerprint: hold the AI turn (other tests install
    // theirs).
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    let key = |scale: f64, upscale: u32| {
        let (mut p, cid) = setup(scale);
        add_upscale(&mut p, cid, 0, upscale);
        let r = Renderer::new(&p, &NoFootage, RenderOpts::default());
        let comp = p.comp(cid).unwrap();
        let ctx = EvalCtx::new(&p, cid, comp, Tick::ZERO);
        let l = &comp.layers[0];
        let base = crate::cache::layer_key(&ctx, l, r.raster_scale(&ctx, l), false, false);
        (base, fold_auto_scale(&r, &ctx, l, base))
    };
    let auto = effectcraft_effects::ai_upscale::SCALE_AUTO;
    let (b150, k150) = key(150.0, auto);
    let (b300, k300) = key(300.0, auto);
    assert!(b150.is_some());
    assert_eq!(b150, b300, "the content key doesn't see the transform");
    assert_ne!(k150, k300);
    assert_eq!(key(151.0, auto).1, key(160.0, auto).1, "the same need step");
    assert_ne!(key(151.0, auto).1, key(170.0, auto).1);
    let (b, k) = key(300.0, 0);
    assert_eq!(b, k, "explicit 2× keeps the key");
    // No key (an uncached layer): still none.
    let (p, cid) = setup(300.0);
    let r = Renderer::new(&p, &NoFootage, RenderOpts::default());
    let comp = p.comp(cid).unwrap();
    assert_eq!(fold_auto_scale(&r, &EvalCtx::new(&p, cid, comp, Tick::ZERO), &comp.layers[0], None), None);
}

/// An Auto layer (200 %) inside a collapsed precomp that zooms 100 → 300 % over
/// the outer comp's 2 s is drawn at 6 on every frame (the chain sampled over the precomp's span,
/// not its matrix at the frame), from one memo entry and one layer key, and an effect's
/// `self_at` render one level down (`Renderer::nested`) plans the same.
#[test]
fn a_zooming_collapsed_precomp_keeps_one_factor() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    // A scale no other test uses (the memo is process-wide).
    let (mut p, inner) = setup(200.0);
    add_upscale(&mut p, inner, 0, effectcraft_effects::ai_upscale::SCALE_AUTO);
    let outer = Comp::new(200, 100, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    let mut pl = build::layer(&mut p, &outer, "Pre", LayerSource::Comp { item: inner }, (200, 100), None);
    pl.switches.collapse = true;
    let last = FrameRate::FPS_30.tick_of(59);
    pl.props.prop_mut("transform/scale").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Vec3([100.0, 100.0, 100.0])), Keyframe::new(last, Value::Vec3([299.0, 299.0, 100.0]))];
    let mut outer = outer;
    outer.layers.push(pl);
    let oid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.into()));
    let r = Renderer::new(&p, &NoFootage, RenderOpts::default());
    let oc = p.comp(oid).unwrap();
    let n0 = computed_here();
    let mut keys = vec![];
    for f in [0, 15, 30, 59] {
        let octx = EvalCtx::new(&p, oid, oc, FrameRate::FPS_30.tick_of(f));
        let collapsed = crate::pipeline::Collapsed { item: inner, property_overrides: vec![], media_overrides: vec![] };
        let (sub, nctx) = r.collapse_into(&octx, &oc.layers[0], &collapsed, 1.0).unwrap();
        let l = &nctx.comp.layers[0];
        let d = drawn_scale(&sub, &nctx, l);
        assert!(close(d, 5.98), "frame {f}: {d}");
        // An effect's own read one level down plans the same.
        assert!(close(drawn_scale(&sub.nested(), &nctx, l), 5.98), "frame {f}: self_at");
        let base = crate::cache::layer_key(&nctx, l, sub.raster_scale(&nctx, l), false, false);
        keys.push(fold_auto_scale(&sub, &nctx, l, base));
    }
    assert_eq!(computed_here(), n0 + 1, "one memo entry for the whole zoom");
    assert!(keys.windows(2).all(|w| w[0] == w[1]), "one layer key: {keys:?}");
}

/// What `memo_key` costs on a heavy collapsed precomp layer (`cargo test -p
/// effectcraft-render --profile gate --lib memo_key_cost -- --ignored --nocapture`): it formats
/// the precomp layer's whole `props` with `Debug` on every call. Measurement only (no assertion
/// on time).
#[test]
#[ignore = "a measurement: prints timings"]
fn memo_key_cost() {
    let _turn = crate::tests_ai::TURN.lock().unwrap_or_else(|p| p.into_inner());
    for (label, effects, keys) in [("light: 3 effects", 3usize, 0usize), ("heavy: 40 effects", 40, 0), ("extreme: 40 effects, 3 props x 200 keys", 40, 200)] {
        let (mut p, inner) = setup(200.0);
        add_upscale(&mut p, inner, 0, effectcraft_effects::ai_upscale::SCALE_AUTO);
        let outer = Comp::new(200, 100, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
        let mut pl = build::layer(&mut p, &outer, "Pre", LayerSource::Comp { item: inner }, (200, 100), None);
        pl.switches.collapse = true;
        for spec in effectcraft_effects::all().into_iter().filter(|s| s.id != effectcraft_effects::ai_upscale::ID).take(effects) {
            let mut next = p.next_id;
            let g = effectcraft_effects::instantiate(spec, &mut Ids(&mut next), spec.name, [200.0, 100.0]);
            p.next_id = next;
            pl.props.sub_mut("effects").unwrap().children.push(g.into());
        }
        if keys > 0 {
            for path in ["transform/scale", "transform/position", "transform/rotation"] {
                let prop = pl.props.prop_mut(path).unwrap();
                let v = prop.value.clone();
                prop.keys = (0..keys).map(|k| Keyframe::new(FrameRate::FPS_30.tick_of(k as i64 % 60), v.clone())).collect();
            }
        }
        let mut outer = outer;
        outer.layers.push(pl);
        let oid = p.add_item("Outer", Label::Sandstone, None, ItemKind::Comp(outer.into()));
        let r = Renderer::new(&p, &NoFootage, RenderOpts::default());
        let oc = p.comp(oid).unwrap();
        let octx = EvalCtx::new(&p, oid, oc, Tick::ZERO);
        let collapsed = crate::pipeline::Collapsed { item: inner, property_overrides: vec![], media_overrides: vec![] };
        let (sub, nctx) = r.collapse_into(&octx, &oc.layers[0], &collapsed, 1.0).unwrap();
        let l = &nctx.comp.layers[0];
        let debug_len = format!("{:?}", oc.layers[0].props).len();
        let n = 2000;
        let t = std::time::Instant::now();
        let mut acc = 0u64;
        for _ in 0..n {
            acc ^= super::memo_key(&sub, &nctx, l).unwrap_or(1);
        }
        let key_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(n);
        let t = std::time::Instant::now();
        for _ in 0..n {
            acc ^= drawn_scale(&sub, &nctx, l).to_bits();
        }
        let call_us = t.elapsed().as_secs_f64() * 1e6 / f64::from(n);
        println!("memo_key {label}: props Debug {debug_len} bytes; memo_key {key_us:.1} us/call; drawn_scale (memo hit) {call_us:.1} us/call ({acc})");
    }
}

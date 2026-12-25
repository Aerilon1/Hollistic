//! CC Particle World emitted from a 3D layer (Emitter ▸ Layer (3D),
//! `effectcraft_effects::emit3d`, the host's `layer_mesh`): the particles leave the cube where the
//! comp draws it (with a camera layer and through the default view), Edges outline it, a moving
//! cube carries its emission, a hidden cube still emits, and editing the cube's motion (even
//! where the frame's cube stands still) re-keys the cached simulation and the layer cache.

use effectcraft_color::Label;
use effectcraft_effects::emit3d;
use effectcraft_keyframe::{Keyframe, Value};
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, Layer, LayerSource, PrimitiveKind, Project, Renderer as R3, Solid, build};
use effectcraft_render::{EvalCtx, Image, NoFootage, RenderOpts, Renderer, cache};
use effectcraft_time::{FrameRate, Tick};
use std::sync::Mutex;

/// The particle cache is shared with `depth_3d`; one render at a time here.
static TURN: Mutex<()> = Mutex::new(());

const W: u32 = 160;
const H: u32 = 120;
const PW: &str = "ec.sim.ccparticleworld";

fn project() -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let mut c = Comp::new(W, H, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
    c.renderer = R3::Advanced3D;
    let cid = p.add_item("Comp", Label::Sandstone, None, ItemKind::Comp(c.into()));
    (p, cid)
}

fn set(l: &mut Layer, path: &str, v: Value) {
    l.props.prop_mut(path).unwrap_or_else(|| panic!("{path}")).value = v;
}

/// A red cube of `size` px at `pos` (comp pixels and z).
fn cube(p: &mut Project, cid: ItemId, pos: [f64; 3], size: f64) -> Layer {
    let comp = p.comp(cid).unwrap().clone();
    let mut l = build::layer(p, &comp, "Product", LayerSource::Primitive { kind: PrimitiveKind::Cube }, (W, H), None);
    for d in ["width", "height", "depth"] {
        set(&mut l, &format!("geometryOptions/{d}"), Value::Scalar(size));
    }
    set(&mut l, "materialOptions/baseColor", Value::Color([1.0, 0.0, 0.0, 1.0]));
    set(&mut l, "transform/position", Value::Vec3(pos));
    l
}

fn camera(p: &mut Project, cid: ItemId) -> Layer {
    let comp = p.comp(cid).unwrap().clone();
    build::layer(p, &comp, "Camera", LayerSource::Camera, (W, H), None)
}

/// A comp-size 2D solid running CC Particle World from `emitter`'s `from` (Surface 0, Edges 1,
/// Volume 2): still small green squares, Hide Behind 3D Layers off unless `hide`.
fn particles(p: &mut Project, cid: ItemId, emitter: &Layer, from: u32, longevity: f64, hide: bool) -> Layer {
    let comp = p.comp(cid).unwrap().clone();
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color: [0.0; 3], width: W, height: H, pixel_aspect: 1.0 }));
    let mut l = build::layer(p, &comp, "Sparks", LayerSource::Solid { item: sid }, (W, H), None);
    set(&mut l, "transform/position", Value::Vec3([W as f64 / 2.0, H as f64 / 2.0, 0.0]));
    let spec = effectcraft_effects::find(PW).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, [W as f64, H as f64]);
    p.next_id = next;
    for (k, v) in [
        ("birthRate", Value::Scalar(2.0)),
        ("longevity", Value::Scalar(longevity)),
        ("physics/velocity", Value::Scalar(0.0)),
        ("physics/gravity", Value::Scalar(0.0)),
        ("physics/extra", Value::Scalar(0.0)),
        ("particle/particleType", Value::Enum(7)),
        ("particle/birthSize", Value::Scalar(0.1)),
        ("particle/deathSize", Value::Scalar(0.1)),
        ("particle/maxOpacity", Value::Scalar(100.0)),
        ("particle/birthColor", Value::Color([0.0, 1.0, 0.0, 1.0])),
        ("particle/deathColor", Value::Color([0.0, 1.0, 0.0, 1.0])),
        (effectcraft_effects::depth3d::PW_BEHIND_3D, Value::Bool(hide)),
        (emit3d::PW_EMITTER, Value::Enum(emit3d::EMITTER_LAYER)),
        (emit3d::PW_EMIT_FROM, Value::Enum(from)),
        (emit3d::PW_EMITTER_LAYER, Value::Layer(Some(emitter.id.0))),
    ] {
        g.prop_mut(k).unwrap_or_else(|| panic!("{k}")).value = v;
    }
    l.props.sub_mut("effects").unwrap().children.push(g.into());
    l
}

fn scene(p: &mut Project, cid: ItemId, layers: Vec<Layer>) {
    p.comp_mut(cid).unwrap().layers = layers.into();
}

fn frame(p: &Project, cid: ItemId, t: f64) -> Image {
    Renderer::new(p, &NoFootage, RenderOpts::default()).comp_frame(cid, Tick::from_seconds_f64(t))
}

fn green(c: [f32; 4]) -> bool {
    c[1] > 0.5 && c[0] < 0.2
}

/// The green pixels of `img`.
fn sparks(img: &Image) -> Vec<(i64, i64)> {
    (0..img.data.len()).filter(|i| green(img.data[*i])).map(|i| ((i % W as usize) as i64, (i / W as usize) as i64)).collect()
}

/// Whether `img` (the cube alone) covers (x, y) or a pixel within `r` of it.
fn near(img: &Image, x: i64, y: i64, r: i64) -> bool {
    (-r..=r).any(|dy| (-r..=r).any(|dx| img.get(x + dx, y + dy)[3] > 0.5))
}

#[test]
fn the_particles_leave_the_cube_where_the_comp_draws_it() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    for with_camera in [true, false] {
        let (mut p, cid) = project();
        let mut product = cube(&mut p, cid, [55.0, 50.0, 30.0], 36.0);
        set(&mut product, "transform/orientation", Value::Vec3([20.0, 35.0, 0.0]));
        let cam = camera(&mut p, cid);
        let pw = particles(&mut p, cid, &product, 0, 10.0, false);
        let mut alone = vec![product.clone()];
        let mut all = vec![pw, product];
        if with_camera {
            alone.push(cam.clone());
            all.push(cam);
        }
        scene(&mut p, cid, alone);
        let silhouette = frame(&p, cid, 0.75);
        scene(&mut p, cid, all);
        let img = frame(&p, cid, 0.75);
        let s = sparks(&img);
        assert!(s.len() > 40, "camera layer {with_camera}: the particles show: {}", s.len());
        for (x, y) in &s {
            assert!(near(&silhouette, *x, *y, 2), "camera layer {with_camera}: ({x}, {y}) is on the cube");
        }
        // Not the Producer's spot (the layer centre): the cube is off centre.
        assert!(!near(&silhouette, 80 + 20, 60, 0) && !s.iter().any(|(x, _)| *x > 95), "camera layer {with_camera}: nothing at the producer");
    }
}

#[test]
fn edges_outline_the_cube_and_the_surface_fills_it() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project();
    let product = cube(&mut p, cid, [80.0, 60.0, 0.0], 40.0);
    let cam = camera(&mut p, cid);
    let inner = |img: &Image| sparks(img).into_iter().filter(|(x, y)| (x - 80).abs() < 10 && (y - 60).abs() < 10).count();
    let surface = particles(&mut p, cid, &product, 0, 10.0, false);
    scene(&mut p, cid, vec![surface, product.clone(), cam.clone()]);
    let a = frame(&p, cid, 0.75);
    let edges = particles(&mut p, cid, &product, 1, 10.0, false);
    scene(&mut p, cid, vec![edges, product, cam]);
    let b = frame(&p, cid, 0.75);
    assert!(inner(&a) > 5, "the surface's front face fills the middle: {}", inner(&a));
    assert_eq!(inner(&b), 0, "edges leave the middle empty");
    assert!(sparks(&b).len() > 40, "the outline shows");
}

#[test]
fn a_moving_cube_carries_its_emission_and_a_hidden_one_still_emits() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project();
    let mut product = cube(&mut p, cid, [40.0, 60.0, 0.0], 20.0);
    product.props.prop_mut("transform/position").unwrap().keys =
        vec![Keyframe::new(Tick::ZERO, Value::Vec3([40.0, 60.0, 0.0])), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Vec3([120.0, 60.0, 0.0]))];
    let cam = camera(&mut p, cid);
    let pw = particles(&mut p, cid, &product, 0, 0.1, false);
    scene(&mut p, cid, vec![pw.clone(), product.clone(), cam.clone()]);
    let early = sparks(&frame(&p, cid, 0.3));
    let late = sparks(&frame(&p, cid, 0.9));
    assert!(!early.is_empty() && !late.is_empty());
    assert!(early.iter().all(|(x, _)| *x < 90), "early, by the cube's start: {early:?}");
    assert!(late.iter().all(|(x, _)| *x > 75), "late, by the cube's end");
    // Hidden (video off): not drawn, still emitting.
    let mut hidden = product;
    hidden.switches.video = false;
    scene(&mut p, cid, vec![pw, hidden, cam]);
    let img = frame(&p, cid, 0.9);
    let s = sparks(&img);
    assert!(!s.is_empty() && s.iter().all(|(x, _)| *x > 75), "the same trail, by the cube's end: {s:?}");
    assert!(img.data.iter().all(|c| c[0] < 0.2), "no red cube");
}

#[test]
fn editing_the_motion_of_the_cubes_parent_re_keys_the_simulation_and_the_layer_cache() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project();
    let comp = p.comp(cid).unwrap().clone();
    // The cube rides a 3D null that moves until 0.25 s and then holds: editing the null's first
    // key moves where the cube came from, not where it stands at 0.5 s (nor the cube itself).
    let mut null = build::layer(&mut p, &comp, "Rig", LayerSource::Null, (W, H), None);
    null.switches.three_d = true;
    let rig = |l: &Layer, from_x: f64| {
        let mut l = l.clone();
        l.props.prop_mut("transform/position").unwrap().keys =
            vec![Keyframe::new(Tick::ZERO, Value::Vec3([from_x, 60.0, 0.0])), Keyframe::new(Tick::from_seconds_f64(0.25), Value::Vec3([110.0, 60.0, 0.0]))];
        l
    };
    let mut product = cube(&mut p, cid, [0.0, 0.0, 0.0], 20.0);
    product.parent = Some(null.id);
    let cam = camera(&mut p, cid);
    let pw = particles(&mut p, cid, &product, 0, 10.0, false);
    let key = |p: &Project| {
        let c = p.comp(cid).unwrap();
        cache::layer_key(&EvalCtx::new(p, cid, c, Tick::from_seconds_f64(0.5)), &c.layers[0], 1.0, false, false)
    };
    let mut run = |from_x: f64| {
        scene(&mut p, cid, vec![product.clone(), cam.clone(), rig(&null, from_x)]);
        let cube_now = frame(&p, cid, 0.5);
        scene(&mut p, cid, vec![pw.clone(), product.clone(), cam.clone(), rig(&null, from_x)]);
        let s = sparks(&frame(&p, cid, 0.5));
        (key(&p), s.iter().map(|(x, _)| *x).min().unwrap_or(i64::MAX), cube_now)
    };
    let (ka, start_a, cube_a) = run(110.0);
    let (kb, start_b, cube_b) = run(70.0);
    assert_eq!(cube_a.data, cube_b.data, "the cube stands in the same place at 0.5 s");
    assert!(ka.is_some(), "the particle layer stays cached");
    assert_ne!(ka, kb, "the edited parent changes the particle layer's key");
    assert!(start_b < start_a - 20, "the new trail starts farther left ({start_b} vs {start_a}), not the cached run's");
    // And the first edit again: the same frame as before.
    assert_eq!(run(110.0).1, start_a);
}

/// A cube whose size animates is built again at each step (not moved as a rigid mesh): its
/// births follow its size.
#[test]
fn a_growing_cube_emits_at_its_size_then() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project();
    let mut product = cube(&mut p, cid, [80.0, 60.0, 0.0], 10.0);
    for d in ["width", "height", "depth"] {
        product.props.prop_mut(&format!("geometryOptions/{d}")).unwrap().keys =
            vec![Keyframe::new(Tick::ZERO, Value::Scalar(10.0)), Keyframe::new(Tick::from_seconds_f64(1.0), Value::Scalar(70.0))];
    }
    let cam = camera(&mut p, cid);
    let pw = particles(&mut p, cid, &product, 1, 0.05, false);
    scene(&mut p, cid, vec![pw, product, cam]);
    let span = |t: f64| {
        let s = sparks(&frame(&p, cid, t));
        assert!(!s.is_empty(), "{t} s: sparks");
        s.iter().map(|(x, _)| *x).max().unwrap_or(0) - s.iter().map(|(x, _)| *x).min().unwrap_or(0)
    };
    let (small, big) = (span(0.15), span(0.95));
    assert!(small < 25 && big > 50, "the edges' span follows the size: {small} px, then {big} px");
}

/// A 3D card's quad comes from its rendered buffer, whose size rounds up at a
/// lower render scale (a 101 px solid was 104 px wide at Quarter). The emitter's mesh is built
/// at Full, so a Quarter preview's cached simulation (the sim key has no render scale) holds the
/// births a Full export makes from scratch.
#[test]
fn a_cards_emission_is_the_same_after_a_lower_resolution_preview() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project();
    let comp = p.comp(cid).unwrap().clone();
    let sid = p.add_item("Card", Label::Red, None, ItemKind::Solid(Solid { color: [1.0, 0.0, 0.0], width: 101, height: 61, pixel_aspect: 1.0 }));
    let mut card = build::layer(&mut p, &comp, "Card", LayerSource::Solid { item: sid }, (101, 61), None);
    card.switches.three_d = true;
    set(&mut card, "transform/position", Value::Vec3([80.0, 60.0, 0.0]));
    let cam = camera(&mut p, cid);
    let previewed = particles(&mut p, cid, &card, 1, 10.0, false);
    // The same layer (and seed) with Producer Position X moved: here it only keys the
    // simulation (the births are on the card, Velocity 0), so this one starts from scratch.
    let mut fresh = previewed.clone();
    fresh.props.prop_mut("effects/#1/producer/producerX").unwrap().value = Value::Scalar(0.001);
    let at =
        |p: &Project, scale: f64| Renderer::new(p, &NoFootage, RenderOpts { scale, ..RenderOpts::default() }).comp_frame(cid, Tick::from_seconds_f64(0.75));
    scene(&mut p, cid, vec![previewed, card.clone(), cam.clone()]);
    let _ = at(&p, 0.25);
    let after_preview = at(&p, 1.0);
    scene(&mut p, cid, vec![fresh, card, cam]);
    let from_scratch = at(&p, 1.0);
    let right = |img: &Image| sparks(img).iter().map(|(x, _)| *x).max().unwrap_or(0);
    assert!(sparks(&from_scratch).len() > 40, "the outline shows");
    assert_eq!(right(&after_preview), right(&from_scratch), "the outline's right edge");
    assert!(after_preview.data == from_scratch.data, "the same frame after a Quarter preview as from scratch");
}

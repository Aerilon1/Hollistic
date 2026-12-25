//! CC Particle World hidden behind the comp's other 3D layers
//! (Hide Behind 3D Layers, `effectcraft_effects::depth3d`): a particle behind an opaque cube is
//! hidden and one in front is drawn; a comp without other 3D layers, and an instance saved before
//! 2466 (the switch missing), render as before.

use effectcraft_color::Label;
use effectcraft_effects::depth3d;
use effectcraft_keyframe::Value;
use effectcraft_project::{BitDepth, Comp, ItemId, ItemKind, Layer, LayerSource, PrimitiveKind, Project, Renderer as R3, Solid, build};
use effectcraft_render::{EvalCtx, Image, NoFootage, RenderOpts, Renderer, cache};
use effectcraft_time::{FrameRate, Tick};
use std::sync::Mutex;

/// The particle cache is shared by the tests here.
static TURN: Mutex<()> = Mutex::new(());

const W: u32 = 160;
const H: u32 = 120;
const PW: &str = "ec.sim.ccparticleworld";

fn project(w: u32, h: u32) -> (Project, ItemId) {
    let mut p = Project::default();
    p.settings.bit_depth = BitDepth::Bpc32;
    let mut c = Comp::new(w, h, FrameRate::FPS_30, Tick::from_seconds_f64(2.0));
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
    let (w, h) = (comp.width, comp.height);
    let mut l = build::layer(p, &comp, "Product", LayerSource::Primitive { kind: PrimitiveKind::Cube }, (w, h), None);
    for d in ["width", "height", "depth"] {
        set(&mut l, &format!("geometryOptions/{d}"), Value::Scalar(size));
    }
    set(&mut l, "materialOptions/baseColor", Value::Color([1.0, 0.0, 0.0, 1.0]));
    set(&mut l, "transform/position", Value::Vec3(pos));
    l
}

fn solid(p: &mut Project, cid: ItemId, w: u32, h: u32, pos: [f64; 3], color: [f32; 3]) -> Layer {
    let comp = p.comp(cid).unwrap().clone();
    let sid = p.add_item("Solid", Label::Red, None, ItemKind::Solid(Solid { color, width: w, height: h, pixel_aspect: 1.0 }));
    let mut l = build::layer(p, &comp, "Solid", LayerSource::Solid { item: sid }, (w, h), None);
    set(&mut l, "transform/position", Value::Vec3(pos));
    l
}

fn camera(p: &mut Project, cid: ItemId) -> Layer {
    let comp = p.comp(cid).unwrap().clone();
    let (w, h) = (comp.width, comp.height);
    build::layer(p, &comp, "Camera", LayerSource::Camera, (w, h), None)
}

fn add_effect(p: &mut Project, l: &mut Layer, id: &str, size: [f64; 2], values: &[(&str, Value)]) {
    let spec = effectcraft_effects::find(id).unwrap();
    let mut next = p.next_id;
    let mut g = effectcraft_effects::instantiate(spec, &mut build::Ids(&mut next), spec.name, size);
    p.next_id = next;
    for (k, v) in values {
        g.prop_mut(k).unwrap_or_else(|| panic!("{k}")).value = v.clone();
    }
    l.props.sub_mut("effects").unwrap().children.push(g.into());
}

/// A comp-size 2D solid running CC Particle World: still green squares at the layer centre's
/// depth `z` (layer widths; + is away from the camera), drawn through the comp camera.
fn particles(p: &mut Project, cid: ItemId, z: f64, hide: Option<bool>) -> Layer {
    particles_with(p, cid, z, hide, &[])
}

/// [`particles`] with more settings (scalars).
fn particles_with(p: &mut Project, cid: ItemId, z: f64, hide: Option<bool>, more: &[(&str, f64)]) -> Layer {
    let comp = p.comp(cid).unwrap().clone();
    let (w, h) = (comp.width, comp.height);
    particles_sized(p, cid, [w, h], [w as f64 / 2.0, h as f64 / 2.0, 0.0], z, hide, more)
}

/// [`particles_with`] on a `size` solid at `pos`.
fn particles_sized(p: &mut Project, cid: ItemId, size: [u32; 2], pos: [f64; 3], z: f64, hide: Option<bool>, more: &[(&str, f64)]) -> Layer {
    let (w, h) = (size[0], size[1]);
    let mut l = solid(p, cid, w, h, pos, [0.0, 0.0, 0.0]);
    let mut v = vec![
        ("birthRate", Value::Scalar(0.2)),
        ("longevity", Value::Scalar(10.0)),
        ("producer/producerZ", Value::Scalar(z)),
        ("producer/radiusX", Value::Scalar(0.0)),
        ("producer/radiusY", Value::Scalar(0.0)),
        ("producer/radiusZ", Value::Scalar(0.0)),
        ("physics/velocity", Value::Scalar(0.0)),
        ("physics/gravity", Value::Scalar(0.0)),
        ("physics/extra", Value::Scalar(0.0)),
        ("particle/particleType", Value::Enum(7)),
        ("particle/birthSize", Value::Scalar(0.3)),
        ("particle/deathSize", Value::Scalar(0.3)),
        ("particle/maxOpacity", Value::Scalar(100.0)),
        ("particle/birthColor", Value::Color([0.0, 1.0, 0.0, 1.0])),
        ("particle/deathColor", Value::Color([0.0, 1.0, 0.0, 1.0])),
    ];
    for (k, x) in more {
        v.retain(|(id, _)| id != k);
        v.push((*k, Value::Scalar(*x)));
    }
    if let Some(on) = hide {
        v.push((depth3d::PW_BEHIND_3D, Value::Bool(on)));
    }
    add_effect(p, &mut l, PW, [w as f64, h as f64], &v);
    if hide.is_none() {
        // Saved in earlier versions: the switch isn't in the instance; opening it adds its legacy default.
        let fx = l.props.sub_mut("effects").unwrap();
        if let Some(effectcraft_project::Node::Group(g)) = fx.children.last_mut() {
            let extras = g.sub_mut("extras").unwrap();
            let leaf = depth3d::PW_BEHIND_3D.rsplit('/').next().unwrap();
            extras.children.retain(|n| !matches!(n, effectcraft_project::Node::Prop(pr) if pr.match_id == leaf));
            assert!(g.prop(depth3d::PW_BEHIND_3D).is_none());
            let spec = effectcraft_effects::find(PW).unwrap();
            let mut next = p.next_id;
            effectcraft_effects::migrate::upgrade_instance(spec, g, &mut build::Ids(&mut next), [w as f64, h as f64]);
            p.next_id = next;
            assert_eq!(g.prop(depth3d::PW_BEHIND_3D).map(|pr| pr.value.clone()), Some(Value::Bool(false)), "opened off");
        }
    }
    l
}

/// The same instance (its seed) with CC Particle World's switch set to `on`.
fn switched(l: &Layer, on: bool) -> Layer {
    let mut l = l.clone();
    let fx = l.props.sub_mut("effects").unwrap();
    if let Some(effectcraft_project::Node::Group(g)) = fx.children.last_mut() {
        g.prop_mut(depth3d::PW_BEHIND_3D).unwrap().value = Value::Bool(on);
    }
    l
}

fn frame(p: &Project, cid: ItemId, t: f64) -> Image {
    Renderer::new(p, &NoFootage, RenderOpts::default()).comp_frame(cid, Tick::from_seconds_f64(t))
}

fn px(img: &Image, x: u32, y: u32) -> [f32; 4] {
    img.get(x as i64, y as i64)
}

fn green(c: [f32; 4]) -> bool {
    c[1] > 0.5 && c[0] < 0.2
}

/// Top to bottom.
fn scene(p: &mut Project, cid: ItemId, layers: Vec<Layer>) {
    p.comp_mut(cid).unwrap().layers = layers.into();
}

#[test]
fn a_particle_behind_a_cube_is_hidden_and_one_in_front_is_drawn() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project(W, H);
    let (cx, cy) = (W / 2, H / 2);
    let product = cube(&mut p, cid, [cx as f64, cy as f64, 0.0], 40.0);
    let cam = camera(&mut p, cid);
    let behind = particles(&mut p, cid, 0.5, Some(true));
    scene(&mut p, cid, vec![behind.clone(), product.clone(), cam.clone()]);
    let img = frame(&p, cid, 0.5);
    let c = px(&img, cx, cy);
    assert!(c[3] > 0.9 && !green(c), "the cube hides the particle behind it: {c:?}");

    let front = particles(&mut p, cid, -0.3, Some(true));
    scene(&mut p, cid, vec![front, product.clone(), cam.clone()]);
    let c = px(&frame(&p, cid, 0.5), cx, cy);
    assert!(green(c), "the particle in front of the cube is drawn: {c:?}");

    // Off (and saved in earlier versions): drawn flat over the cube, as before.
    for hide in [Some(false), None] {
        let flat = particles(&mut p, cid, 0.5, hide);
        scene(&mut p, cid, vec![flat, product.clone(), cam.clone()]);
        let c = px(&frame(&p, cid, 0.5), cx, cy);
        assert!(green(c), "{hide:?}: the particle covers the cube: {c:?}");
    }
}

/// A particle beside the cube (no surface in front of it) is drawn whole: the same pixels as with
/// the switch off.
#[test]
fn a_particle_beside_the_cube_is_drawn_whole() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project(W, H);
    let product = cube(&mut p, cid, [30.0, 30.0, 0.0], 20.0);
    let cam = camera(&mut p, cid);
    let on = particles(&mut p, cid, 0.5, Some(true));
    let off = switched(&on, false);
    scene(&mut p, cid, vec![on, product.clone(), cam.clone()]);
    let a = frame(&p, cid, 0.5);
    scene(&mut p, cid, vec![off, product, cam]);
    let b = frame(&p, cid, 0.5);
    let (cx, cy) = (W / 2, H / 2);
    assert!(green(px(&a, cx, cy)), "nothing in front of the particle: {:?}", px(&a, cx, cy));
    let diff: Vec<usize> = (0..a.data.len()).filter(|i| a.data[*i] != b.data[*i]).collect();
    assert!(
        diff.is_empty(),
        "the switch changes nothing where no surface is nearer: {} px differ, first {:?}: {:?} vs {:?}",
        diff.len(),
        diff.first().map(|i| (i % W as usize, i / W as usize)),
        diff.first().map(|i| a.data[*i]),
        diff.first().map(|i| b.data[*i])
    );
}

/// No other 3D layer (or none drawn): the frame is the one the switch-off instance draws.
#[test]
fn a_comp_without_other_3d_layers_renders_as_before() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project(W, H);
    let cam = camera(&mut p, cid);
    let mut hidden = cube(&mut p, cid, [80.0, 60.0, 0.0], 40.0);
    hidden.switches.video = false;
    let back = solid(&mut p, cid, W, H, [80.0, 60.0, 0.0], [0.1, 0.1, 0.3]);
    for extra in [None, Some(hidden)] {
        let pl = particles(&mut p, cid, 0.5, Some(true));
        let mut off = vec![switched(&pl, false)];
        let mut on = vec![pl];
        for v in [&mut on, &mut off] {
            v.extend(extra.clone());
            v.push(cam.clone());
            v.push(back.clone());
        }
        scene(&mut p, cid, on);
        let a = frame(&p, cid, 0.5);
        scene(&mut p, cid, off);
        let b = frame(&p, cid, 0.5);
        let diff: Vec<usize> = (0..a.data.len()).filter(|i| a.data[*i] != b.data[*i]).collect();
        assert!(
            diff.is_empty(),
            "the same pixels with the switch on and off: {} px differ, first {:?}: {:?} vs {:?}",
            diff.len(),
            diff.first().map(|i| (i % W as usize, i / W as usize)),
            diff.first().map(|i| a.data[*i]),
            diff.first().map(|i| b.data[*i])
        );
    }
}

/// The particle layer's cached frame follows its occluders: moving the cube changes its key
/// with the switch on; with it off the key ignores the cube, as before.
#[test]
fn the_particle_layers_key_covers_its_occluders_only_with_the_switch_on() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let key = |p: &Project, cid: ItemId| {
        let c = p.comp(cid).unwrap();
        cache::layer_key(&EvalCtx::new(p, cid, c, Tick::from_seconds_f64(0.5)), &c.layers[0], 1.0, false, false)
    };
    for on in [true, false] {
        let (mut p, cid) = project(W, H);
        let cam = camera(&mut p, cid);
        let product = cube(&mut p, cid, [80.0, 60.0, 0.0], 40.0);
        let mut moved = product.clone();
        set(&mut moved, "transform/position", Value::Vec3([60.0, 60.0, 0.0]));
        let pl = particles(&mut p, cid, 0.5, Some(on));
        scene(&mut p, cid, vec![pl.clone(), product, cam.clone()]);
        let a = key(&p, cid);
        scene(&mut p, cid, vec![pl, moved, cam]);
        let b = key(&p, cid);
        if on {
            assert_ne!(a, b, "a moved occluder changes the key");
        } else {
            assert_eq!(a, b, "the switch off: the key ignores the cube");
        }
    }
}

#[test]
fn saved_instances_read_the_switch_off() {
    let (fx, id) = (PW, depth3d::PW_BEHIND_3D);
    assert_eq!(effectcraft_effects::migrate::legacy_default(fx, id), Some(Value::Bool(false)), "{fx}");
    let spec = effectcraft_effects::find(fx).unwrap();
    let ps = spec.params.iter().find(|ps| ps.id == id).unwrap_or_else(|| panic!("{fx}: {id}"));
    assert_eq!(ps.default, Value::Bool(true), "{fx}: new instances hide");
}

// ----------------------------------------------------------------

/// The depth buffer lines up with the effect's pixel grid on an owner
/// smaller than the comp, parented, offset, scaled and turned (2D), and on a turned 3D owner in
/// front of the cube: a big particle behind a small cube is hidden exactly where the cube covers
/// the comp (and drawn as with the switch off everywhere else).
#[test]
fn the_hidden_part_lines_up_with_the_cube_on_any_owner() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    for three_d in [false, true] {
        let (mut p, cid) = project(W, H);
        let product = cube(&mut p, cid, [95.0, 55.0, 0.0], 24.0);
        let cam = camera(&mut p, cid);
        let mut parent = solid(&mut p, cid, 10, 10, [70.0, 50.0, 0.0], [1.0, 1.0, 1.0]);
        parent.switches.video = false;
        let big = [("particle/birthSize", 4.0), ("particle/deathSize", 4.0)];
        let z = if three_d { 1.0 } else { 0.6 };
        let mut on = particles_sized(&mut p, cid, [80, 60], [30.0, 10.0, if three_d { -40.0 } else { 0.0 }], z, Some(true), &big);
        on.parent = Some(parent.id);
        set(&mut on, "transform/scale", Value::Vec3([120.0, 120.0, 100.0]));
        if three_d {
            on.switches.three_d = true;
            set(&mut on, "transform/rotationY", Value::Scalar(25.0));
        } else {
            set(&mut on, "transform/rotation", Value::Scalar(20.0));
        }
        let off = switched(&on, false);
        let render = |p: &mut Project, layers: Vec<Layer>| {
            scene(p, cid, layers);
            frame(p, cid, 0.5)
        };
        let a = render(&mut p, vec![on, product.clone(), cam.clone(), parent.clone()]);
        let b = render(&mut p, vec![off, product.clone(), cam.clone(), parent.clone()]);
        let alone = render(&mut p, vec![product, cam, parent]);
        let alone = &alone;
        let (mut hidden, mut kept) = (0, 0);
        for i in 0..b.data.len() {
            let (x, y) = (i % W as usize, i / W as usize);
            if !green(b.data[i]) {
                continue;
            }
            // The cube's coverage 2 px around (the effect buffer is resampled onto the comp:
            // its turned, scaled pixels blend a 1-2 px fringe at the cube's edge).
            let around = (-2i64..=2).flat_map(|dy| (-2i64..=2).map(move |dx| alone.get(x as i64 + dx, y as i64 + dy)[3]));
            let (lo, hi) = around.fold((1.0f32, 0.0f32), |(lo, hi), a| (lo.min(a), hi.max(a)));
            if lo > 0.98 {
                assert!(!green(a.data[i]), "3D owner {three_d}: ({x}, {y}) behind the cube is hidden: {:?}", a.data[i]);
                hidden += 1;
            } else if hi < 0.02 {
                assert_eq!(a.data[i], b.data[i], "3D owner {three_d}: ({x}, {y}) beside the cube is drawn as before");
                kept += 1;
            }
        }
        assert!(hidden > 100 && kept > 100, "3D owner {three_d}: the particle covers the cube and more: {hidden} hidden, {kept} kept");
    }
}

/// A layer whose effect reads the depth-testing layer (Set Matte ▸ Take
/// Matte From Layer) keeps its pixels in its own cached buffer: its key follows that layer's
/// occluders too (the cube moving changes what the particles show).
#[test]
fn a_layer_reading_the_particle_layer_keys_its_occluders() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let key = |p: &Project, cid: ItemId| {
        let c = p.comp(cid).unwrap();
        cache::layer_key(&EvalCtx::new(p, cid, c, Tick::from_seconds_f64(0.5)), &c.layers[0], 1.0, false, false)
    };
    let (mut p, cid) = project(W, H);
    let cam = camera(&mut p, cid);
    let product = cube(&mut p, cid, [80.0, 60.0, 0.0], 40.0);
    let mut moved = product.clone();
    set(&mut moved, "transform/position", Value::Vec3([60.0, 60.0, 0.0]));
    let pl = particles(&mut p, cid, 0.5, Some(true));
    let mut reader = solid(&mut p, cid, W, H, [80.0, 60.0, 0.0], [1.0, 1.0, 1.0]);
    add_effect(&mut p, &mut reader, "ec.channel.setmatte", [W as f64, H as f64], &[("takeMatteFromLayer", Value::Layer(Some(pl.id.0)))]);
    scene(&mut p, cid, vec![reader.clone(), pl.clone(), product, cam.clone()]);
    let a = key(&p, cid);
    scene(&mut p, cid, vec![reader, pl, moved, cam]);
    let b = key(&p, cid);
    assert!(a.is_some(), "the reader stays cached");
    assert_ne!(a, b, "a moved occluder of the read layer changes the reader's key");
}

/// Without a camera layer CC Particle World draws through its own Effect
/// Camera (not the comp's default camera the 3D layers render through): nothing is hidden, the
/// frame is the switch-off one.
#[test]
fn without_a_camera_layer_the_particles_draw_as_before() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project(W, H);
    let product = cube(&mut p, cid, [80.0, 60.0, 0.0], 40.0);
    let on = particles(&mut p, cid, 0.5, Some(true));
    let off = switched(&on, false);
    scene(&mut p, cid, vec![on, product.clone()]);
    let a = frame(&p, cid, 0.5);
    scene(&mut p, cid, vec![off, product]);
    let b = frame(&p, cid, 0.5);
    assert!(green(px(&a, W / 2, H / 2)), "drawn over the cube: {:?}", px(&a, W / 2, H / 2));
    assert_eq!(a.data, b.data);
}

/// The spike's cost measurement: a 1080p Advanced 3D comp with a cube and CC
/// Particle World on a 2D solid, timed with the switch on and off (the difference is route A's
/// extra cost: the occluders' depth render and the per-pixel test). Run by hand:
/// `cargo test -p effectcraft-render --profile gate --test it depth_3d::spike -- --ignored --nocapture`.
#[test]
#[ignore = "measurement: prints numbers, run with --ignored --nocapture"]
fn spike_1080p_cost() {
    let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let (mut p, cid) = project(1920, 1080);
    let product = cube(&mut p, cid, [960.0, 540.0, 0.0], 400.0);
    let cam = camera(&mut p, cid);
    // A spray through the cube: particles in front, inside and behind it.
    let spray = [
        ("birthRate", 4.0),
        ("producer/radiusX", 0.3),
        ("producer/radiusY", 0.2),
        ("producer/radiusZ", 0.4),
        ("particle/birthSize", 0.02),
        ("particle/deathSize", 0.02),
    ];
    let on = particles_with(&mut p, cid, 0.0, Some(true), &spray);
    let off = particles_with(&mut p, cid, 0.0, Some(false), &spray);
    // One frame of `p` at frame `i` (a new time each: the layer cache can't answer it).
    let once = |p: &Project, i: usize| {
        let r = Renderer::new(p, &NoFootage, RenderOpts::default());
        let t = std::time::Instant::now();
        let _ = r.comp_frame(cid, Tick::from_seconds_f64(1.0 + i as f64 / 30.0));
        t.elapsed().as_secs_f64() * 1000.0
    };
    let mut cube_only = p.clone();
    scene(&mut cube_only, cid, vec![product.clone(), cam.clone()]);
    let mut flat = p.clone();
    scene(&mut flat, cid, vec![off, product.clone(), cam.clone()]);
    scene(&mut p, cid, vec![on, product, cam]);
    let _ = (once(&flat, 0), once(&p, 0), once(&cube_only, 0));
    // Alternating triples (the machine may be busy): the medians.
    let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
    for i in 1..=7 {
        c.push(once(&cube_only, i));
        a.push(once(&flat, i));
        b.push(once(&p, i));
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let (tc, ta, tb) = (med(&mut c), med(&mut a), med(&mut b));
    println!(
        "spike 2466 @1080p (median of 7 alternating, CPU): cube alone {tc:.1} ms, cube + particles flat {ta:.1} ms, hidden {tb:.1} ms (+{:.1} ms)",
        tb - ta
    );
}
